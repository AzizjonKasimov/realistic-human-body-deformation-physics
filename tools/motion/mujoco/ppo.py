"""Trains the movement AI in the MuJoCo copy of the fighter with PPO, two
fighters a world practising against each other by `pair_env.PairPractice`'s
rules, every world at once on the GPU (`pair_gpu.PairGpu`, MuJoCo Warp; the
user's decision of 2026-12-16 to train only there), so it runs in
`.venv_mjwarp`:

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\ppo.py --out output\\mujoco\\runs\\RUN [--minutes 5] [--worlds 2048] [--init RUN0\\policy.pt]

Each run first plays a few seconds of practice on the GPU beside the same
worlds in `PairPractice` on the CPU, move by move, and stops if the two part
(`test_pair_gpu.lockstep_check`; `--check-actions 0` skips it): a rule
changed in `PairPractice` and not in `PairGpu` never trains. A check that
passed is not made again while nothing it hangs on has changed
(`test_pair_gpu.practice_key`; `--check-again`).

The AI is shaped to go straight into the engine (`export_to_engine.py`):
what it sees normalised by running statistics, as the engine's actor's input
batch norm does (eps 1e-3, no clipping), then four layers of 256 ReLU units
and the tanh of the mean (`xqc.Actor`); the numbers the copy never varies
(its last action's toes) are masked, so that the engine's values of them
cannot reach it. Its first actions hold the stance (the output's bias), with
noise to try others. Its actions are tanh-squashed Gaussians, the pre-tanh
draw kept so that PPO's ratio needs no squashing term.

PPO as rsl_rl's (MIT) and CleanRL's (MIT) `ppo_continuous_action` do it:
clipped ratio 0.2, GAE (0.99, 0.95), 5 epochs of 4 minibatches a rollout of
24 actions (with 2,048 worlds, rsl_rl's 24 steps of 4,096 robots), the
learning rate adapted to keep each update's KL near 0.01; a try that runs out
of time (20 s) is valued on, a fall ends it.

With `--rises SHARE` practice goes on after a fall (`pair_env.RISES`), the AI
getting its fighter up by itself, and SHARE of the fighters begin their tries on
the floor: for an AI that already knows how (`riser.py` teaches it from nothing,
`merge_riser.py` makes one AI of that and of the one that fights). The AI is told
when it is down, as it is told its move. What keeps the floor from spoiling its
balance, as it did in the engine's practice of 2026-12-11: a fall still ends its
try as a failure, at `--fall-cost`; its input statistics stay as they are, since
statistics that took in the floor shrank the small leans balance turns on 4 to 6
times; and the moments down have a trial noise of their own (`--down-noise`) and
are weighed among themselves.

Writes into `--out`: `log.csv` (each update: samples, pay, falls a
fighter-minute, each move's speed), `policy.pt` (the AI, its normaliser and
its stats, `export_to_engine.py` reads it; `policy_<minutes>.pt` too with
`--save-every`, `policy_<millions>M.pt` with `--save-samples`),
`command.txt` and `summary.txt`.
"""

from __future__ import annotations

import argparse
import csv
import functools
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import (ACT, ACTION_SECONDS, ADVANCE, ARM_PLACES, BACK_PAY, BLOCK, JOINTS, KICK, LEG_PLACES, MOVE, MOVE_AGE_MOST,  # noqa: E402
                         NECK_AND_HEAD, OBS, PLACE, RETREAT, STAND, seen_now)

# What the copy never varies, masked from the AI (indices of what it sees):
# its last action's toes (stiff feet). With `--rises` their places tell it
# instead that its fighter is down on the floor (the first, which an AI that gets
# up by itself sees) and, for the learner's value alone, that the other is
# (`pair_env.DOWN_SEEN`, `OTHER_DOWN_SEEN`).
MASKED = [60 + 16, 60 + 17]
# Where the start-of-run checks that passed are kept, one small file each (`test_pair_gpu.practice_key`).
CHECKED = Path(__file__).resolve().parents[3] / "output" / "mujoco" / "checked"
TOLD = list(MASKED)
# What the AI does: each joint's aim (16), then its pelvis's and chest's
# turn, the engine's outputs 18 and 19, then what it asks of its toes'
# muscles, the engine's 16 and 17 (`fighter_env.TOES`), then of its shoulder
# blades, the engine's 20 and 21 (`fighter_env.BLADES`), then which arm a punch is
# thrown with (`fighter_env.ARM`): each came last, so that
# an AI from before it had them goes on as it was, asking them nothing
# (`load_actor`). A run with `--still-blades` leaves the blades out altogether, and
# one with `--still-toes` both, for a control beside one with them, which must be
# known before anything is sized.
STILL_TOES, STILL_BLADES = "--still-toes" in sys.argv, "--still-blades" in sys.argv
OUTS = JOINTS + 2 + (0 if STILL_TOES else 2 if STILL_BLADES else 5)
TRUNK_OUTS = [JOINTS, JOINTS + 1]
# Each shoulder blade's output, the lead one's first, if it has them.
BLADE_OUTS = [JOINTS + 4, JOINTS + 5] if OUTS > JOINTS + 4 else []
# The output that picks a punch's arm, if it has one, the rear one over 0 (`pair_env.ONE_PUNCH`), and how widely it is
# tried: it is asked for only as a punch's key takes effect, and learned from those moments alone (`used`).
ARM_OUT = JOINTS + 6 if OUTS > JOINTS + 6 else None
ARM_NOISE = 0.5


def engine_action(a: torch.Tensor) -> torch.Tensor:
    """The AI's actions as the engine's 23 (`one_ai::free_turns`,
    `toes_asked`, `trunk_turns`, `BLADE_AIMS`, `ARM_CHOICE`): the toes' two, the shoulder
    blades' two and the punch's arm, its last, zero for an AI without them."""
    a = nn.functional.pad(a, (0, JOINTS + 7 - a.shape[1]))
    trunk, toes, rest = a[:, JOINTS:JOINTS + 2], a[:, JOINTS + 2:JOINTS + 4], a[:, JOINTS + 4:]
    return torch.cat([a[:, :JOINTS], toes, trunk, rest], dim=1)


def with_new_outs(rows: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    """A saved AI's numbers for each of its outputs ((outputs, ...)), of one from before it had
    its toes or its shoulder blades, with `value` for theirs."""
    missing = OUTS - rows.shape[0]
    return rows if missing <= 0 else torch.cat([rows, torch.full((missing, *rows.shape[1:]), value, device=rows.device)])


JAB_SEEN, CROSS_SEEN, AGE_SEEN = 54, 55, 56
# And where it is told to step in, and out.
STEPS_SEEN = [MOVE + ADVANCE, MOVE + RETREAT]
# The info columns logged (`pair_env.INFO_NAMES`, by name), how hard each landing on the head
# turned it and the weight behind its fist last.
INFO = ["task", "effort", "guard", "jump", "speed", "move", "proper", "landed", "landing_speed", "punched",
        "guard_hit", "guard_hit_speed", "head_turn", "landing_weight", "body_speed", "eyes", "ends", "down", "rose", "crowd",
        "place_off", "tiring", "straight", "kicked", "kick_landed", "kick_speed", "kick_up", "kick_told", "kick_push",
        "kick_hit", "kick_low", "kick_foul", "kick_out", "kick_fell", "kick_felled", "kick_over", "kick_back", "hurt", "hurt_fell",
        "blocks", "rear", "other_down", "arms_left", "walks", "went", "pushes"]
NORM_EPS = 1e-3  # as `xqc.Norms`'s batch norm
WIDTH, DEPTH = 256, 4  # as `xqc.Actor` (ACTOR_WIDTH, ACTOR_DEPTH)


def widened(kept: torch.Tensor, unseen: float = 0.0) -> torch.Tensor:
    """What a saved AI kept for each number it saw (the last axis: a first layer's weights, a
    normaliser's statistics), where those numbers lie now (`fighter_env.seen_now`), with
    `unseen` for the ones it never saw: a first layer with 0 for them answers as it did."""
    out = torch.full((*kept.shape[:-1], OBS), unseen, dtype=kept.dtype, device=kept.device)
    out[..., seen_now(kept.shape[-1])] = kept
    return out


def is_down(obs: torch.Tensor) -> torch.Tensor:
    """Whether each fighter is down on the floor, by what it is told ((n, 1), bool)."""
    return obs[:, TOLD[:1]] > 0.5


# -- the practising worlds, on the GPU ---------------------------------------------------------

class GpuCopies:
    """The pairs' practice on the GPU (`pair_gpu.PairGpu`): `worlds` worlds, rows 2w and 2w + 1
    world w's fighters; `reset` and `step` give torch tensors on the GPU and `step` takes them,
    the info columns `info` by name. The tries ended are tallied on the GPU and read by `stats`
    once an update, so that no action waits on the CPU reading them."""

    def __init__(self, folder: Path, worlds: int, seed: int, vary: bool, info, pay: str):
        import pair_env as pe
        from pair_gpu import PairGpu

        self.copies = PairGpu(Path(folder), worlds, seed, vary=vary, pay=pay)
        dev = self.copies.dev
        names = list(pe.INFO_NAMES)
        self.columns = torch.as_tensor([names.index(name) for name in info], device=dev)
        self.count = 2 * worlds
        self.lengths = torch.zeros(self.count, dtype=torch.long, device=dev)
        self.returns = torch.zeros(self.count, device=dev)
        self.ended = []

    def reset(self) -> torch.Tensor:
        self.lengths.zero_()
        self.returns.zero_()
        self.ended = []
        return self.copies.reset()

    def step(self, actions: torch.Tensor):
        """Every fighter one action: (what each sees next, its pay, whether it fell, whether its
        try ran out, what it saw as its try ended, its info rows)."""
        obs, pay, fell, out, final, infos = self.copies.step(actions)
        done = fell | out
        self.lengths += 1
        self.returns += pay
        # Each try ended this action: its length, what it earned, whether it fell (0 elsewhere).
        self.ended.append((torch.where(done, self.lengths, 0), torch.where(done, self.returns, 0.0), fell & done))
        self.lengths.masked_fill_(done, 0)
        self.returns.masked_fill_(done, 0.0)
        return obs, pay, fell, out, final, infos[:, self.columns]

    def stats(self) -> dict:
        """The tries ended since the last call: each one's length, what it earned, whether it fell."""
        if not self.ended:
            return {"length": [], "return": [], "fell": []}
        lengths, returns, fell = (torch.stack(parts).flatten() for parts in zip(*self.ended))
        self.ended = []
        kept = lengths > 0
        return {"length": lengths[kept].tolist(), "return": returns[kept].tolist(), "fell": fell[kept].tolist()}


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

    def _load_from_state_dict(self, state, prefix, *rest):
        """Set from a saved one, which may be an AI's that saw fewer numbers (`widened`): the rest at
        mean 0 and variance 1 until they are measured."""
        for name, unseen in (("mean", 0.0), ("var", 1.0), ("mask", 1.0)):
            if len(state[prefix + name]) < len(self.mean):
                state[prefix + name] = widened(state[prefix + name], unseen)
        super()._load_from_state_dict(state, prefix, *rest)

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
    """The learner's value of a moment, from what the AI sees (`x`, normalised)
    and, with `told`, who is down (`TOLD`, from `obs` as seen)."""

    def __init__(self, told: bool = False):
        super().__init__()
        self.told = told
        self.net = nn.Sequential(
            nn.Linear(OBS + len(TOLD) * told, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128),
            nn.ELU(), nn.Linear(128, 1)
        )

    def forward(self, x: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, obs[:, TOLD]], dim=1) if self.told else x).squeeze(-1)

    def load(self, saved: dict) -> None:
        """Set from a saved AI's (`save`), which may not have been told yet, or may be of an AI that
        saw fewer numbers (`widened`)."""
        state = {k: v.clone() for k, v in saved["critic"].items()}
        first, seen = state["net.0.weight"], saved["obs"]
        # (What it was told came after all the AI saw: the numbers it sees since go between.)
        if first.shape[1] - seen > len(TOLD) * self.told:
            raise SystemExit("--keep-critic: that critic was told who is down (--rises); go on with --rises")
        first, told = widened(first[:, :seen]), first[:, seen:]
        told = nn.functional.pad(told, (0, len(TOLD) * self.told - told.shape[1]))
        state["net.0.weight"] = torch.cat([first, told], dim=1)
        self.load_state_dict(state)


def load_actor(actor: Actor, state: dict) -> None:
    """`actor` set from a saved one; an AI from before the trunk turned (16
    outputs) gets the trunk's two at zero (the stance's turn), and one from
    before it had its toes, or its shoulder blades, theirs at zero (at rest; where
    the chest's turn has them), their trial noise as a
    new AI's, and one from before it saw the other's body
    (`fighter_env.BODY_PARTS`) no weight on it (`widened`)."""
    state = {k: v.clone() for k, v in state.items()}
    state["body.0.weight"] = widened(state["body.0.weight"])
    for name, value in (("mean.weight", 0.0), ("mean.bias", 0.0), ("log_std", math.log(0.3))):
        state[name] = with_new_outs(state[name], value)
    actor.load_state_dict(state)


class Player(nn.Module):
    """A saved AI as it plays, without trial noise: what it answers (before the
    tanh) to what each fighter sees. Of a `riser.py`'s teacher, the fighter's
    answer on its feet and the teacher's down on the floor."""

    def __init__(self, saved: dict):
        super().__init__()
        ai = saved.get("fighter", saved)
        self.actor, self.norm = Actor(np.zeros(OUTS, dtype=np.float32)), Normaliser(OBS)
        load_actor(self.actor, {k: v.cpu() for k, v in ai["actor"].items()})
        self.norm.load_state_dict({k: v.cpu() for k, v in ai["norm"].items()})
        self.riser = None
        if "riser" in saved:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from xqc import Actor as RiserActor

            self.riser = RiserActor(OBS, OUTS)
            riser = {k: v.clone() for k, v in saved["riser"].items()}
            # A teacher from before the AI saw the other's body: no weight on it (`widened`), its
            # batch norm's statistics of it as a new one's.
            riser["body.1.weight"] = widened(riser["body.1.weight"])
            for name, unseen in (("weight", 1.0), ("bias", 0.0), ("running_mean", 0.0), ("running_var", 1.0)):
                riser[f"body.0.{name}"] = widened(riser[f"body.0.{name}"], unseen)
            for name in ("mean.weight", "mean.bias", "log_std.weight", "log_std.bias"):
                riser[name] = with_new_outs(riser[name])
            self.riser.load_state_dict(riser)
        self.eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        mean = self.actor(self.norm(obs))
        if self.riser is None:
            return mean
        return torch.where(is_down(obs), self.riser(obs)[0], mean)


def stance_action(folder: Path) -> np.ndarray:
    """The action that aims every joint at the stance (`one_ai::free_action`
    of turns 0)."""
    import json

    meta = json.loads((folder / "fighter_meta.json").read_text(encoding="utf-8"))
    ranges = np.array(meta["turn_ranges"])
    joints = 2.0 * (0.0 - ranges[:, 0]) / (ranges[:, 1] - ranges[:, 0]) - 1.0
    # The trunk turned as the stance turns it: 0.
    return np.concatenate([joints, np.zeros(OUTS - JOINTS)]).astype(np.float32)


@functools.lru_cache(maxsize=None)
def ones_at(places: tuple, device: torch.device) -> torch.Tensor:
    """A row of the AI's outputs, 1 at `places` and 0 elsewhere: made once (made at each call, its places
    went to the GPU each time, which the learning waited for)."""
    row = torch.zeros(OUTS, device=device)
    row[list(places)] = 1.0
    return row


def walk_log_std(log_std: torch.Tensor, obs: torch.Tensor, boost: float) -> torch.Tensor:
    """The trial noise's log spread for each moment (`log_std`, a row each), the legs' `boost`
    times wider while the fighter is on its way to its place (`pair_env.PLACES`): a step back is
    a new way of moving the feet, which small trials around a lean never find."""
    if boost <= 1.0:
        return log_std
    legs = math.log(boost) * ones_at(tuple(LEG_PLACES), obs.device)
    return log_std + (obs[:, PLACE].abs() > pair_near()).float()[:, None] * legs


def pair_near() -> float:
    import pair_env

    return pair_env.PLACE_NEAR


# The outputs a kick is thrown with: the legs', the back's, the trunk's turn, and the arms', whose swing back drives
# the leg forward (`pair_env.KICK_EFFORT_FREE`).
KICK_OUTS = LEG_PLACES + [0, 1] + TRUNK_OUTS + ARM_PLACES[0] + ARM_PLACES[1] + BLADE_OUTS


def kick_log_std(log_std: torch.Tensor, obs: torch.Tensor, boost: float) -> torch.Tensor:
    """The trial noise's log spread for each moment (`log_std`, a row each), `boost` times wider for what
    throws a kick while one is under way (`KICK_OUTS`), as a punch's arm's is (`punch_log_std`)."""
    if boost <= 1.0:
        return log_std
    parts = math.log(boost) * ones_at(tuple(KICK_OUTS), obs.device)
    return log_std + (obs[:, KICK] > 0.5).float()[:, None] * parts


# The outputs a block is held with: a kick's, and the neck's and the head's.
BLOCK_OUTS = KICK_OUTS + NECK_AND_HEAD


@torch.no_grad()
def block_as_it_stands(first: nn.Linear, norm: "Normaliser") -> None:
    """An AI that never blocked (`first` its first layer) answers a block's key at first as it does told to stand: none of
    the moves' numbers on, which is all it would see of it otherwise, is nothing it has met."""
    stand = MOVE + STAND
    norm.mean[BLOCK], norm.var[BLOCK] = 0.0, 0.1
    spread = lambda at: torch.sqrt(norm.var[at] + NORM_EPS)  # noqa: E731
    first.weight[:, BLOCK] = first.weight[:, stand] * spread(BLOCK) / spread(stand)


def punch_log_std(log_std: torch.Tensor, obs: torch.Tensor, boost: float) -> torch.Tensor:
    """The trial noise's log spread for each moment: the AI's own, and while
    a punch is under way `boost` times wider for its arm, its shoulder blade and the
    trunk's turn (a jab's the lead arm, a cross's the rear), as the engine's practice
    throws punches boldly (`--bold-punches`)."""
    out = log_std.expand(obs.shape[0], -1)
    if boost <= 1.0:
        return out
    jab = (obs[:, JAB_SEEN] > 0.5).float()[:, None]
    cross = (obs[:, CROSS_SEEN] > 0.5).float()[:, None]
    lead = ones_at(tuple(ARM_PLACES[0] + TRUNK_OUTS + BLADE_OUTS[:1]), obs.device)
    rear = ones_at(tuple(ARM_PLACES[1] + TRUNK_OUTS + BLADE_OUTS[1:]), obs.device)
    return out + math.log(boost) * (jab * lead + cross * rear)


def tally(info: torch.Tensor) -> dict[str, float]:
    """What a round's log says of its actions (`INFO`'s columns, a row each), worked out on the GPU and
    read once: means, sums, and means over some rows alone (not a number where there were none)."""
    of = {name: info[:, i] for i, name in enumerate(INFO)}
    landed, guarded, up = of["landed"] > 0, of["guard_hit"] > 0, of["down"] < 0.5
    over = lambda name, rows: (of[name] * rows).sum() / rows.sum()  # noqa: E731
    said = {name: of[name].mean() for name in ("task", "effort", "guard", "jump", "eyes", "ends", "down", "crowd")}
    said |= {f"{name}, all": of[name].sum() for name in ("punched", "landed", "proper", "guard_hit", "rose")}
    said |= {f"{name} landing": over(name, landed) for name in ("landing_speed", "head_turn", "landing_weight")}
    said["guard_hit_speed"] = over("guard_hit_speed", guarded)
    said |= {f"{name} up": over(name, up) for name in ("place_off", "tiring")}
    for move in range(3):
        rows = of["move"] == move
        said[f"speed {move}"], said[f"body_speed {move}"] = over("speed", rows), over("body_speed", rows)
    kicks, told = of["kick_landed"] > 0, of["kick_told"] > 0
    said |= {f"{name}, all": of[name].sum() for name in ("kicked", "kick_landed", "kick_fell", "kick_felled")}
    said |= {"kick_speed": over("kick_speed", kicks), "kick_up": over("kick_up", kicks), "kick_push": over("kick_push", told),
             "kick_hit": over("kick_hit", told), "kick_low": over("kick_low", told), "kick_foul": over("kick_foul", told),
             "low blows": ((of["kick_low"] > of["kick_hit"]) * told).sum() / told.sum(),
             "kick_out": over("kick_out", of["kick_out"] > 0), "kick_back": over("kick_back", of["kick_over"] > 0),
             "hurt": of["hurt"].mean(), "hurt_fell, all": of["hurt_fell"].sum()}
    # What is done to one who blocks, and to one who does not: the other's strikes, each in the row beside his.
    other = lambda name: of[name].reshape(-1, 2).flip(1).reshape(-1)  # noqa: E731
    blocks = of["blocks"] > 0.5
    for who, rows in (("who blocks", blocks), ("who stands", ~blocks & up & (of["other_down"] < 0.5))):
        minutes = rows.sum() * ACTION_SECONDS / 60.0
        said[f"head hits at one {who}"] = ((other("landed") > 0) * rows).sum() / minutes
        said[f"body hits at one {who}"] = ((other("kick_told") > 0) * (other("kick_hit") > 60.0) * rows).sum() / minutes
    said |= {"blocks": blocks.float().mean(), "blocked at one who blocks": ((other("guard_hit") > 0) * blocks).sum()
             / (blocks.sum() * ACTION_SECONDS / 60.0), "rear": of["rear"].sum() / of["punched"].sum(), "arms_left": of["arms_left"].mean(),
             "punched, down": (of["punched"] * (of["other_down"] > 0.5)).sum(), "landed, down": (of["landed"] * (of["other_down"] > 0.5)).sum(),
             "kicked, down": (of["kicked"] * (of["other_down"] > 0.5)).sum(), "kicks landed, down": (of["kick_landed"] * (of["other_down"] > 0.5)).sum()}
    # How fast those go who are told to walk on, in, out and into the other, and how much of the time they are.
    said |= {"walks": (of["walks"] != 0.0).float().mean(), "went in": over("went", (of["walks"] > 0.0) & (of["pushes"] < 0.5)),
             "went out": over("went", of["walks"] < 0.0), "went into him": over("went", of["pushes"] > 0.5)}
    off = torch.rad2deg(torch.arccos(of["straight"].clamp(-1.0, 1.0)))
    said["straight landing"] = (off * landed).sum() / landed.sum()
    return dict(zip(said, torch.stack(list(said.values())).tolist()))


def gaussian_log_prob(u, mean, log_std, punches=None):
    """How likely each row's answers `u` were; with `punches`, whether its punch's arm was asked for
    (`used`), that output's alone where it was."""
    each = -0.5 * ((u - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    return (each if punches is None else each * used(punches)).sum(-1)


def used(punches: torch.Tensor) -> torch.Tensor:
    """Which of the AI's outputs did anything, a row each: all, but the one that picks a punch's arm where no punch
    of its own began (`punches`, (n,)). Learned from the other moments too, it would learn from chance."""
    out = torch.ones((len(punches), OUTS), device=punches.device)
    if ARM_OUT is not None:
        out[:, ARM_OUT] = punches
    return out


def save(path: Path, actor: Actor, norm: Normaliser, folder: Path, samples: int, minutes: float, critic=None,
         down_log_std=None) -> None:
    import pair_env

    torch.save(
        {
            # Whether it learned with a place of its own (`--places`), which its sights then tell it
            # (`pair_env.practise_as`).
            "places": pair_env.PLACES,
            # The trial noise down on the floor (`--rises`).
            **({} if down_log_std is None else {"down_log_std": down_log_std.detach().cpu()}),
            # The critic, for `--keep-critic` to go on from.
            **({} if critic is None else {"critic": {k: v.cpu() for k, v in critic.state_dict().items()}}),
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
    parser.add_argument("--worlds", type=int, default=2048,
                        help="worlds of two fighters practising at once on the GPU (2,048 or more keep it busy)")
    parser.add_argument("--check-actions", type=int, default=100,
                        help="actions the start-of-run check plays on the GPU beside PairPractice (0: no check)")
    parser.add_argument("--check-again", action="store_true",
                        help="make the start-of-run check though it passed before with the same AI, rules, settings and body")
    parser.add_argument("--steps", type=int, default=24, help="actions each fighter takes per update")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--lr", type=float,
                        help="the learning rate to start from, before its KL sets it: 3e-4 for a new AI, 1e-5 with --init, "
                             "since at 3e-4 the first update of a run that went on from a quiet AI moved it a thousand "
                             "times as far as --kl asks (a KL of 11 to 22: price11, price12, rise2, 2026-12-20)")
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
    parser.add_argument("--pay", choices=["damage", "rock", "hard", "cube"], default="damage",
                        help="the punches paid by how hard they turn the struck head (damage, the user's decision of "
                             "2026-12-14), that and their chance to rock the struck fighter (rock, 2026-12-15, "
                             "pair_env.rock_share), or the turning paid by its square with that chance (hard, "
                             "pair_env.hard_share) or by its cube (cube, 2026-12-21, pair_env.cube_share)")
    parser.add_argument("--samples", type=float, default=0.0,
                        help="stop after this many samples (0: at --minutes), so that runs slowed by other work compare")
    parser.add_argument("--actor-freeze", type=int, default=0, help="with --init: updates at first that teach the new critic alone")
    parser.add_argument("--held-arm-noise", action="store_true", help="hold the arms' and trunk's trial noise for a whole punch")
    parser.add_argument("--norm-count", type=float, default=2e5, help="with --init: the count the input statistics go on from (small: they adapt to the new practice)")
    parser.add_argument("--punch-boost", type=float, default=1.0, help="while a punch is under way, its arm's and the trunk's trial noise this many times wider")
    parser.add_argument("--walk-boost", type=float, default=1.0,
                        help="with --places: the legs' trial noise this many times wider while a fighter is on its way to its place")
    parser.add_argument("--held-leg-noise", type=int, default=0, metavar="ACTIONS",
                        help="with --places: hold the legs' trial noise for this many actions at a time while a fighter is on "
                             "its way to its place, so that a try swings a leg one way rather than trembling (as "
                             "--held-arm-noise for a punch); 0: drawn afresh each action")
    parser.add_argument("--held-kick-noise", type=int, default=0, metavar="ACTIONS",
                        help="with --kicks: hold the trial noise of what throws a kick (KICK_OUTS) for this many actions at a time while a kick "
                             "is under way, so that a try swings a leg out rather than trembling; 0: drawn afresh each action")
    parser.add_argument("--arm-noise", type=float, default=0.0, help="the arms' trial noise to start from (before the tanh), so that an AI that never punched tries punches")
    parser.add_argument("--blade-noise", type=float, default=0.15,
                        help="with --init: the shoulder blades' trial noise to start from (before the tanh), for an AI from "
                             "before it moved them: 1 cm of a blade's 7, and twice that while a punch goes out with "
                             "--punch-boost 2")
    parser.add_argument("--fixed-weight", action="store_true",
                        help="a boxer's 2.9 kg behind every cross and 1.3 behind every jab (pair_env.PUNCH_WEIGHT), as before "
                             "2026-12-16, for a control: not the weight the arm carries along the punch (pair_env.ARM_WEIGHT, "
                             "as the engine's AI fighters')")
    parser.add_argument("--fist-any-way", action="store_true",
                        help="a fist lands whichever way it goes, as before 2026-12-26, for a control: not only while it goes "
                             "the way it points (pair_env.FIST_WAY, as the game's)")
    parser.add_argument("--straight", type=float, default=0.0, metavar="DEGREES",
                        help="pay a landing in full only while the fist flies within so many degrees of the way it and its "
                             "forearm point, less the further off, nothing at a right angle (pair_env.STRAIGHT; 0: however it flies)")
    parser.add_argument("--step-pay", choices=["hips", "body"], default="hips",
                        help="pay a step by how fast the hips go (as before) or the whole body's centre of mass, "
                             "so that bending forward no longer pays as a step back (pair_env.STEP_PAY)")
    parser.add_argument("--punch-hips-free", action="store_true",
                        help="no pay for the hips standing still while a punch goes out, so the body may drive "
                             "or step into it (pair_env.PUNCH_STILL False; the user's decision of 2026-12-17)")
    parser.add_argument("--keep-critic", action="store_true",
                        help="with --init: go on from its critic too, for the same practice going on (no --actor-freeze needed)")
    parser.add_argument("--eyes", type=float, default=0.0,
                        help="what turning the face off the other fighter costs, a radian past the 25 degrees the eyes "
                             "turn themselves, an action (pair_env.EYES; 0: nothing, as before 2026-12-19)")
    parser.add_argument("--ends", type=float, default=0.0,
                        help="what resting the trunk, neck and legs on the ends of their ranges costs, a radian past nine "
                             "tenths of the way, an action (pair_env.ENDS; 0: nothing, as before 2026-12-20; 5 keeps a "
                             "boxer's stance, 1 changed nothing)")
    parser.add_argument("--crowding", type=float, default=0.0,
                        help="what standing nearer the other than --crowding-room costs, a body height nearer, an action "
                             "(pair_env.CROWDING; 0: nothing, as before 2026-12-21)")
    parser.add_argument("--crowding-room", type=float, help="how far apart the hips are left free of it, in body heights "
                                                            "(pair_env.CROWDING_ROOM; 0.45 when left out)")
    parser.add_argument("--still-toes", action="store_true",
                        help="leave the toes of whole feet to their spring (`OUTS`), for a control beside a run that uses them")
    parser.add_argument("--still-blades", action="store_true",
                        help="leave the shoulder blades where the chest's turn has them (`OUTS`), for a control beside a run "
                             "that moves each by itself")
    parser.add_argument("--places", action="store_true",
                        help="give each fighter a place of its own, which its steps' keys move as far back as in, and pay "
                             "every moment for standing there, in place of the key's speed (pair_env.PLACES)")
    parser.add_argument("--place-cost", type=float, default=0.0, metavar="SHARE",
                        help="with --places: what standing off its place costs a fighter told to step until it is there, as a share of "
                             "the pay it misses (pair_env.PLACE_COST)")
    parser.add_argument("--hurts", type=float, default=0.0, metavar="SHARE",
                        help="the share of the tries in which a hard kick to the body and a hard landing on the head hurt the one they "
                             "land on for a while, as in the game (pair_env.HURTS; 0: in none, as before 2027-01-01)")
    parser.add_argument("--hit-cost", type=float, default=0.0, metavar="SHARE",
                        help="what a hit costs the one it lands on, as a share of what the same harm pays the one who struck, so that "
                             "an AI learns to keep out of it (pair_env.HIT_COST; 0: nothing, as before 2027-01-01)")
    parser.add_argument("--low-cost", type=float, default=1.0, metavar="TIMES",
                        help="with --kicks: how many times what it would earn in the belly a kick's hit below the belt costs the kicker, and "
                             "with --hit-cost the one kicked (pair_env.LOW_COST)")
    parser.add_argument("--up-pay", type=float, default=0.0,
                        help="what every action on its feet earns besides, so that with --hit-cost falling down is no way out (pair_env.UP_PAY)")
    parser.add_argument("--guard-school", action="store_true",
                        help="with --kicks and --init: a learner for the moments alone in which a kick of the other's comes at a fighter "
                             "who strikes nothing himself (PairGpu.threatened), as --kick-school is for its kicks: the AI of --fighter, or "
                             "--init, answers all the rest, and the fighter copies the two into one after it (lay_moves.py --guard). Its "
                             "trial noise starts at --kick-noise, held for --held-kick-noise actions")
    parser.add_argument("--blocks", action="store_true",
                        help="the fighters block, a seventh key that is held: their arms stop what meets them then (pair_env.BLOCKS), on a "
                             "copy with a block's bits (build_model.py)")
    parser.add_argument("--blockers", type=int, default=2,
                        help="with --kicks and --blocks: how many players who hold the block's key most of the time there are beside the others")
    parser.add_argument("--holders", type=int, default=0,
                        help="with --kicks: how many of the players hold a step's key, walk on and on with it, and press the rest meanwhile "
                             "(pair_env.HOLDER)")
    parser.add_argument("--walk-school", action="store_true",
                        help="learn to walk on alone, in, out and into the other, while a step's key is held: the AI of --init, or of --fighter, "
                             "answers all else (lay_moves.py --walker then teaches it)")
    parser.add_argument("--pushed-school", action="store_true",
                        help="learn to be walked into while he only stands, and to stay on his feet for it: the AI of --init, or of --fighter, "
                             "answers all else (lay_moves.py --pushed then teaches it)")
    parser.add_argument("--guard-times", type=float, default=1.0, metavar="TIMES",
                        help="how many times fighter_env.GUARD_COST a hand off its guard costs: a walker paid for his speed let his sink")
    parser.add_argument("--walk-pay", type=float, default=0.0, metavar="PAY",
                        help="what an action of walking on at the speed asked pays (pair_env.WALK_PAY, WALK_SPEEDS)")
    parser.add_argument("--block-school", action="store_true",
                        help="with --blocks and --init: a learner for the moments alone in which a fighter blocks, as --guard-school is for "
                             "those of a kick coming: the AI of --fighter, or --init, answers all the rest, and the fighter copies the two into "
                             "one after it (lay_moves.py --blocker)")
    parser.add_argument("--fallen-school", action="store_true",
                        help="with --hit-the-fallen and --init: a learner for the moments alone in which the other is down and the fighter on "
                             "its feet, as --block-school is for its blocks: walking in on him and striking at him there "
                             "(lay_moves.py --over)")
    parser.add_argument("--leaves", type=float, default=0.0, metavar="SHARE",
                        help="with --hit-the-fallen: the share of the tries in which a player walks away from one who is down in place of in on "
                             "him (pair_env.LEAVES)")
    parser.add_argument("--halfway", type=float, metavar="SHARE",
                        help="with --rises: how many of those who begin a try on the floor are halfway up rather than lying (pair_env.START_HALFWAY)")
    parser.add_argument("--fallen-near", type=float, nargs=2, metavar=("LEAST", "MOST"),
                        help="with --hit-the-fallen: how near his middle a player goes before he strikes at one who is down, drawn for each try "
                             "between the two, in body heights (pair_env.FALLEN_NEAR)")
    parser.add_argument("--one-punch", action="store_true",
                        help="the AI picks the arm of each punch itself, whichever punch's key came (pair_env.ONE_PUNCH)")
    parser.add_argument("--hit-the-fallen", action="store_true",
                        help="with --rises: the players walk in on a fighter who is down and strike at him (pair_env.HIT_THE_FALLEN)")
    parser.add_argument("--one-down", action="store_true",
                        help="with --hit-the-fallen: every try begins with one of the two on the floor and is over once both stand (pair_env.ONE_DOWN)")
    parser.add_argument("--knocks", type=float, default=0.0, metavar="SHARE",
                        help="with --rises: in this share of the tries one of the two is knocked out soon after they begin, limp for up to --limp "
                             "seconds (pair_env.KNOCKS)")
    parser.add_argument("--limp", type=float, default=0.0, metavar="MOST",
                        help="with --rises: how long, at the most, one who begins a try lying lies there limp, in seconds (pair_env.LIMP)")
    parser.add_argument("--tiring", type=float, default=0.0,
                        help="what tiring its arms costs, a whole muscle's strength a second, an action, the punching arm "
                             "free for its first 0.2 s (pair_env.TIRING; 0: nothing, as before 2026-12-21)")
    parser.add_argument("--tired-arms", type=float, default=1.0, metavar="LEAST",
                        help="how weak an arm may begin a try, as a share of its strength (pair_env.TIRED_ARMS; 1: fresh)")
    parser.add_argument("--punch-creep", type=float, default=0.0, metavar="MOST",
                        help="how far each punch leaves a fighter ahead of its place, at most, in body heights, as the engine's "
                             "do past the copy's (pair_env.PUNCH_CREEP; 0: no more than the copy's own)")
    parser.add_argument("--near-starts", action="store_true",
                        help="begin a third of the tries with the two too near each other (pair_env.NEAR_SPACINGS)")
    parser.add_argument("--mashers", action="store_true",
                        help="two of the seven players a try draws from mash the punches, one as soon as the last is over, "
                             "and never step back (pair_env.PLAYERS_MASHING)")
    parser.add_argument("--kicks", action="store_true",
                        help="the fighters strike with their legs (a sixth key), paid for the damage, two of the nine players a try "
                             "draws from kicking as soon as the last blow is over (pair_env.KICKS, PLAYERS_KICKING), on a copy "
                             "with a kick's bits (build_model.py)")
    parser.add_argument("--kickers", type=int, default=2, help="with --kicks: how many kickers there are beside the seven other players")
    parser.add_argument("--kick-toward", type=float, default=0.0,
                        help="with --kicks: what bringing a foot to the other's body or head earns, as a share of a full hit's pay, "
                             "for an AI that has never kicked (pair_env.KICK_TOWARD_SHARE)")
    parser.add_argument("--fist-toward", type=float, default=0.0,
                        help="with --hit-the-fallen: what bringing a punch's fist to the jaw of one who lies on the floor earns, as a share "
                             "of a knockout's pay (pair_env.FIST_TOWARD_SHARE)")
    parser.add_argument("--kick-pay", type=float, default=1.0,
                        help="with --kicks: how many times a knockout's landing a leg's full hit of the body earns (pair_env.KICK_PAY)")
    parser.add_argument("--kick-back-pay", type=float, default=BACK_PAY,
                        help="with --kicks: what both feet on the floor again soon after a hit earn, as a share of what it earned "
                             "(pair_env.KICK_BACK_PAY)")
    parser.add_argument("--kick-room", type=float, nargs=2, metavar=("NEAR", "FAR"),
                        help="with --kicks: how near and how far, hips to hips in body heights, a kicker kicks from (pair_env.KICK_NEAR, KICK_FAR)")
    parser.add_argument("--toward-until", type=int, default=0, metavar="SAMPLES",
                        help="with --kick-toward: that pay goes down steadily to nothing by so many samples (0: it stays)")
    parser.add_argument("--kick-school", action="store_true",
                        help="with --kicks and --init: a learner for the kicks alone. It answers while a kick is under way, on its feet, "
                             "and the AI of --init, which stays as it is, all the rest, so that nothing holds its steps of learning "
                             "small to keep the other moves; the fighter copies the two into one after it (lay_moves.py --kicker), as "
                             "it did getting up (riser.py)")
    parser.add_argument("--fighter", type=Path,
                        help="with --kick-school: the AI that answers all the rest (default: that of --init), for a learner that goes on "
                             "from one of its own runs")
    parser.add_argument("--kick-noise", type=float, default=0.8, help="with --kick-school: the learner's trial noise to start from")
    parser.add_argument("--kick-boost", type=float, default=1.0,
                        help="with --kicks: the trial noise of what throws a kick (KICK_OUTS) this many times wider while one is under way")
    parser.add_argument("--pushes", action="store_true",
                        help="shove each fighter at the chest now and then, forward or back, so that its balance "
                             "stands up to what the copy lacks (pair_env.PUSHES; the user's go of 2026-12-18)")
    parser.add_argument("--muscle-time", type=float, nargs=3, metavar=("BUILT", "LOW", "HIGH"),
                        help="how long the muscles take to follow what the AI asks, in seconds, on top of switching on: "
                             "as built, and the range the varied copies draw it from (fighter_env.MUSCLE_TIME_DEFAULT "
                             "and MUSCLE_TIMES; 0.02 0.01 0.05 when left out). The engine's follow at once; at 0.005 "
                             "the copy's legs move most like them (same_start.py, 2026-12-20)")
    parser.add_argument("--fall-cost", type=float, default=0.0,
                        help="what a fall costs the fighter that fell, besides all the pay it would have had after it "
                             "(about 95, a hundred actions' worth; 0: nothing more)")
    parser.add_argument("--rises", type=float, metavar="SHARE",
                        help="practice goes on after a fall, the AI getting its fighter up by itself, and this share of the "
                             "fighters begin their tries on the floor (pair_env.RISES; the user's go of 2026-12-20)")
    parser.add_argument("--down-noise", type=float, default=0.15,
                        help="with --rises: the trial noise down on the floor to start from (before the tanh)")
    parser.add_argument("--critic-lr", type=float, default=3e-4,
                        help="with --rises: the value's own learning rate, since it has the whole floor to learn (with "
                             "--actor-freeze, before the AI follows it); without, the value's is the AI's")
    parser.add_argument("--noise-scale", type=float, default=1.0,
                        help="with --init: the trial noise this many times the AI's it goes on from. The game plays an AI "
                             "without any, and the habits it then falls by are ones its trial noise shakes it out of: "
                             "spine9 fell 0.70 times a fighter-minute without, 0.49 with 0.1 of it (2026-12-20)")
    parser.add_argument("--damage-pay", type=float, default=1.0,
                        help="this many times the pay for a punch's damage to the head (fighter_env.LANDING_PAY, "
                             "read by PairPractice and PairGpu as they are built)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "command.txt").write_text(shlex.join(["python"] + sys.argv) + "\n", encoding="utf-8")
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("training runs on the GPU (MuJoCo Warp), and PyTorch sees no CUDA GPU")
    device = torch.device("cuda")
    # Matrices multiplied on the card's tensor cores, in 32-bit numbers whose factors are rounded to
    # TF32, as robot learning's trainers do: a quarter off the learning's time. It moves the AI's answers
    # by 0.3% of its trial noise, a twentieth of what an update may (a KL of 5e-4; bf16 would by five
    # times as much as an update may; measured on 2026-12-27 on sh1_blades).
    torch.backends.cuda.matmul.allow_tf32 = True

    stance = stance_action(args.folder)
    rises = args.rises is not None
    # (An AI that gets up by itself is told when it is down.)
    masked = [i for i in MASKED if not (rises and i == TOLD[0])]
    actor, critic, norm = Actor(stance).to(device), Critic(told=rises).to(device), Normaliser(OBS, masked).to(device)
    down_log_std = nn.Parameter(torch.full((OUTS,), math.log(args.down_noise), device=device))
    newly_seen = []
    if args.init:
        saved = torch.load(args.init, map_location=device, weights_only=False)
        load_actor(actor, saved["actor"])
        if BLADE_OUTS and len(saved["actor"]["log_std"]) <= BLADE_OUTS[0]:
            with torch.no_grad():
                actor.log_std[BLADE_OUTS] = math.log(args.blade_noise)
        if ARM_OUT is not None and len(saved["actor"]["log_std"]) <= ARM_OUT:
            with torch.no_grad():
                actor.log_std[ARM_OUT] = math.log(ARM_NOISE)
        if args.keep_critic:
            if "critic" not in saved:
                raise SystemExit(f"--keep-critic: {args.init} was saved without its critic (before 2026-12-19, or given new outputs since)")
            critic.load(saved)
        kept_mask = norm.mask.clone()
        norm.load_state_dict(saved["norm"])
        norm.mask.copy_(kept_mask)
        # Numbers the AI gone on from never saw (masked there): their first
        # layer's weights to zero, so that it acts at first exactly as it did,
        # and their statistics measured afresh below.
        newly_seen = [i for i in saved.get("masked", []) if i not in masked]
        # The other's body, its place, or its last action's shoulder blades, for an AI from before it saw
        # them (`load_actor` gave them no weight).
        before = seen_now(saved["actor"]["body.0.weight"].shape[1])
        newly_seen = [before[i] for i in newly_seen] + [i for i in range(OBS) if i not in before]
        with torch.no_grad():
            first = next(layer for layer in actor.body if isinstance(layer, nn.Linear))
            first.weight[:, newly_seen] = 0.0
            if rises and TOLD[0] in newly_seen:
                raise SystemExit(f"--rises: {args.init} has not learned to get up; make it one that has (riser.py, merge_riser.py)")
            if "down_log_std" in saved:
                down_log_std.copy_(with_new_outs(saved["down_log_std"], math.log(args.down_noise)))
    if args.arm_noise > 0.0:
        with torch.no_grad():
            arms = [4, 5, 6, 10, 11, 12]
            actor.log_std[arms] = torch.maximum(actor.log_std[arms], torch.full((len(arms),), math.log(args.arm_noise), device=device))
    if args.noise_scale != 1.0:
        with torch.no_grad():
            actor.log_std += math.log(args.noise_scale)
    # With `--kick-school`, `--guard-school` or `--block-school`, the AI that answers whatever the learner does not.
    fighter = None
    schools = args.kick_school + args.guard_school + args.block_school + args.fallen_school + args.walk_school + args.pushed_school
    if schools:
        if (not (args.kicks and args.init) or schools > 1 or args.block_school and not args.blocks
                or args.fallen_school and not args.hit_the_fallen):
            raise SystemExit("the schools need --kicks and --init (--block-school --blocks too, --fallen-school --hit-the-fallen), "
                             "and one of them at a time")
        fighter = Player(torch.load(args.fighter or args.init, map_location="cpu", weights_only=False)).to(device)
        with torch.no_grad():
            actor.log_std.fill_(math.log(args.kick_noise))
    learned = list(actor.parameters()) + list(critic.parameters()) + ([down_log_std] if rises else [])
    lr = args.lr or (1e-5 if args.init and fighter is None else 3e-4)
    parts = [{"params": learned}]
    if rises:
        parts = [{"params": list(actor.parameters()) + [down_log_std]}, {"params": list(critic.parameters()), "lr": args.critic_lr}]
    opt = torch.optim.Adam(parts, lr=lr, eps=1e-5, fused=True)

    def spread_of(obs, log_std, down_std):
        """The trial noise's log spread for each moment: `punch_log_std`'s, and down on the floor
        its own."""
        out = walk_log_std(punch_log_std(log_std, obs, args.punch_boost), obs, args.walk_boost)
        out = kick_log_std(out, obs, args.kick_boost)
        return torch.where(is_down(obs), down_std, out) if rises else out


    def learns(obs):
        """Which of the moments just seen the learner answers ((n, 1), bool): all, or with `--kick-school` those of a
        kick, on its feet, with `--guard-school` those in which the other's comes, and with `--block-school` those in which
        it blocks, and with `--fallen-school` those in which the other is down and it is not."""
        if args.fallen_school:
            return copies.copies.over_him()[:, None]
        if args.pushed_school:
            return copies.copies.pushed_now()[:, None]
        if args.walk_school:
            return (obs[:, STEPS_SEEN] > 0.5).any(dim=1, keepdim=True) & ~is_down(obs)
        if args.guard_school:
            return copies.copies.threatened()[:, None]
        if args.block_school:
            return obs[:, BLOCK:BLOCK + 1] > 0.5
        return ((obs[:, KICK:KICK + 1] > 0.5) & ~is_down(obs)) if fighter is not None else torch.ones_like(obs[:, :1], dtype=torch.bool)

    # Read by PairPractice and PairGpu as they are built, in this process.
    import fighter_env

    if args.punch_body_jump is not None:
        fighter_env.PUNCH_BODY_JUMP = args.punch_body_jump
    # The user's idea (2026-12-17), punches paid far more for the damage they do: before pair_gpu
    # is imported, which bakes LANDING_PAY into its kernels as it loads.
    if "pair_gpu" in sys.modules and args.damage_pay != 1.0:
        raise SystemExit("--damage-pay must be set before pair_gpu is imported")
    fighter_env.LANDING_PAY *= args.damage_pay
    fighter_env.GUARD_COST *= args.guard_times
    if args.grip:
        fighter_env.SOLE_GRIP = tuple(args.grip)
    if args.muscle_time:
        fighter_env.MUSCLE_TIME_DEFAULT, *times = args.muscle_time
        fighter_env.MUSCLE_TIMES = tuple(times)
    import pair_env

    if args.fixed_weight:
        pair_env.ARM_WEIGHT = False
    pair_env.FIST_WAY = not args.fist_any_way
    # (Before pair_gpu is imported, as LANDING_PAY above.)
    pair_env.STRAIGHT = math.cos(math.radians(args.straight)) if args.straight > 0.0 else 0.0
    pair_env.STEP_PAY = args.step_pay
    pair_env.PUNCH_STILL = not args.punch_hips_free
    pair_env.PUSHES = args.pushes
    pair_env.EYES, pair_env.ENDS = args.eyes, args.ends
    pair_env.CROWDING, pair_env.PLACES = args.crowding, args.places
    pair_env.PLACE_COST, pair_env.HURTS, pair_env.WALK_PAY = args.place_cost, args.hurts, args.walk_pay
    pair_env.HIT_COST, pair_env.UP_PAY, pair_env.LOW_COST = args.hit_cost, args.up_pay, args.low_cost
    pair_env.TIRING, pair_env.TIRED_ARMS, pair_env.PUNCH_CREEP = args.tiring, args.tired_arms, args.punch_creep
    if args.near_starts:
        pair_env.START_SPACINGS = pair_env.NEAR_SPACINGS
    if args.mashers:
        pair_env.PLAYERS = pair_env.PLAYERS_MASHING
    if args.kicks:
        pair_env.KICKS, pair_env.PLAYERS = True, pair_env.players_kicking(args.kickers, args.blockers if args.blocks else 0, args.holders)
        pair_env.KICK_TOWARD_SHARE, pair_env.KICK_PAY, pair_env.KICK_BACK_PAY = args.kick_toward, args.kick_pay, args.kick_back_pay
        if args.kick_room:
            pair_env.KICK_NEAR, pair_env.KICK_FAR = args.kick_room
    pair_env.BLOCKS, pair_env.ONE_PUNCH, pair_env.HIT_THE_FALLEN = args.blocks, args.one_punch, args.hit_the_fallen
    pair_env.LIMP, pair_env.ONE_DOWN, pair_env.FIST_TOWARD_SHARE = args.limp, args.one_down, args.fist_toward
    pair_env.KNOCKS, pair_env.LEAVES = args.knocks, args.leaves
    if args.walk_school:
        # Everybody walks in and out, and strikes at nobody, but for one in five who stands there to be walked into.
        pair_env.HOLDER_STRIKES, pair_env.PLAYERS = False, np.array([pair_env.HOLDER] * 4 + [pair_env.IDLE])
    if args.pushed_school:
        # Half of them walk in on the other nearly all the time, and half only stand there.
        pair_env.HOLDER_PUSHES, pair_env.PLAYERS = True, np.array([pair_env.HOLDER, pair_env.IDLE])
    if args.halfway is not None:
        pair_env.START_HALFWAY = args.halfway
    pair_env.FALLEN_NEAR = tuple(args.fallen_near or pair_env.FALLEN_NEAR)
    if args.crowding_room is not None:
        pair_env.CROWDING_ROOM = args.crowding_room
    if rises:
        pair_env.RISES, pair_env.START_DOWN = True, args.rises
        if [pair_env.DOWN_SEEN, pair_env.OTHER_DOWN_SEEN] != TOLD:
            raise SystemExit("ppo.TOLD is not where the practice tells who is down")
    if args.check_actions > 0:
        # The GPU's practice beside PairPractice's, move by move, played by the AI the run starts
        # from: training stops here if a rule differs between them.
        # Not again with the same AI, rules, settings and body as it passed with before (`practice_key`).
        from test_pair_gpu import PolicyActions, lockstep_check, practice_key

        began = time.perf_counter()
        how = dict(worlds=16, moves=args.check_actions, pay=args.pay)
        starting = {"actor": actor.state_dict(), "norm": norm.state_dict()}
        passed = CHECKED / f"{practice_key(args.folder, starting, **how)}.txt"
        if passed.exists() and not args.check_again:
            print(f"start-of-run check, passed before with this AI and these rules, settings and body: {passed.read_text(encoding='utf-8')}",
                  flush=True)
        else:
            bad, said = lockstep_check(args.folder, PolicyActions(starting, 77), **how)
            if bad:
                raise SystemExit(f"the GPU's practice no longer follows PairPractice's ({said}): bring pair_gpu.PairGpu in "
                                 f"step with pair_env.PairPractice; `test_pair_gpu.py --lockstep` shows where they part")
            print(f"start-of-run check ({time.perf_counter() - began:.0f} s): {said}", flush=True)
            passed.parent.mkdir(parents=True, exist_ok=True)
            passed.write_text(f"{time.strftime('%Y-%m-%d %H:%M')}, {said}", encoding="utf-8")
    copies = GpuCopies(args.folder, args.worlds, args.seed, not args.no_vary, INFO, args.pay)
    n = copies.count
    obs = copies.reset()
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
            obs = copies.step(engine_action(torch.tanh(u)))[0]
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
                if BLOCK in newly_seen:
                    block_as_it_stands(first, norm)
            print(f"went on from {args.init}: {len(newly_seen)} numbers it never saw, their weights at 0", flush=True)
        copies.stats()
    buf_obs = torch.zeros(T, n, OBS, device=device)
    buf_u = torch.zeros(T, n, OUTS, device=device)
    buf_logp = torch.zeros(T, n, device=device)
    buf_rew = torch.zeros(T, n, device=device)
    buf_done = torch.zeros(T, n, device=device)
    buf_val = torch.zeros(T, n, device=device)
    buf_mean = torch.zeros(T, n, OUTS, device=device)
    buf_its = torch.ones(T, n, dtype=torch.bool, device=device)
    # Where a punch of its own began, whose arm it had picked (`used`).
    buf_punches = torch.zeros(T, n, device=device)
    arm_columns = torch.zeros(1, OUTS, dtype=torch.bool, device=device)
    arm_columns[0, [4, 5, 6, 10, 11, 12] + TRUNK_OUTS + BLADE_OUTS] = True
    held_eps = torch.zeros(n, OUTS, device=device)
    was_punching = torch.zeros(n, dtype=torch.bool, device=device)
    age_before = torch.zeros(n, device=device)
    leg_columns = torch.zeros(1, OUTS, dtype=torch.bool, device=device)
    leg_columns[0, LEG_PLACES] = True
    held_legs = torch.zeros(n, OUTS, device=device)
    was_walking = torch.zeros(n, dtype=torch.bool, device=device)
    acted = 0
    kick_columns = torch.zeros(1, OUTS, dtype=torch.bool, device=device)
    kick_columns[0, KICK_OUTS] = True
    held_kick = torch.zeros(n, OUTS, device=device)
    was_kicking = torch.zeros(n, dtype=torch.bool, device=device)
    held_guard, was_guarding = torch.zeros(n, OUTS, device=device), torch.zeros(n, dtype=torch.bool, device=device)
    block_columns = torch.zeros(1, OUTS, dtype=torch.bool, device=device)
    block_columns[0, BLOCK_OUTS] = True
    blocked_for = torch.zeros(n, device=device)

    log = open(args.out / "log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    writer.writerow(["update", "minutes", "samples", "samples_per_s", "pay", "try_seconds", "falls_per_min", "task",
                     "effort", "guard", "jump", "stand_speed", "advance_speed", "retreat_speed", "std", "lr", "kl",
                     "punches_per_min", "landed_share", "landing_speed", "proper_pay", "guard_hit_share", "guard_hit_speed",
                     "valued_on", "head_turn", "landing_weight", "advance_body_speed", "retreat_body_speed",
                     "eyes_off", "past_ends", "down_share", "rises_per_min", "down_noise", "crowd_cm",
                     "place_off_cm", "tiring", "landed_off_degrees", "kicks_per_min", "kick_landed_share", "kick_push", "kick_speed",
                     "kick_up", "kick_out", "kick_fell_share", "kick_felled_share", "kick_hit", "kick_low", "low_blow_share", "kick_foul", "kick_back",
                     "hurt_share", "blows_falls_per_min", "blocks_share", "blocked_per_min", "head_hits_per_min_blocking",
                     "head_hits_per_min_standing", "body_hits_per_min_blocking", "body_hits_per_min_standing", "arms_left", "rear_share",
                     "punches_at_the_fallen_per_min", "of_them_landed", "kicks_at_the_fallen_per_min", "of_those_landed",
                     "walks_share", "walk_in_speed", "walk_out_speed", "push_speed"])
    down_std = down_log_std if rises else None
    start = time.perf_counter()
    samples, update = 0, 0
    next_save = args.save_every if args.save_every > 0 else float("inf")
    save_at = sorted(args.save_samples)
    print(f"{args.worlds} worlds of two fighters on the GPU; {T * n:,} samples an update", flush=True)
    while True:
        minutes = (time.perf_counter() - start) / 60.0
        if minutes >= args.minutes or 0 < args.samples <= samples:
            break
        if args.toward_until:
            copies.copies.kick_toward.fill_(args.kick_toward * max(1.0 - samples / args.toward_until, 0.0))
        infos = []
        # The learner's value put on each try out of time, the mean over the
        # rollout: where it drifts far from what a try earns, the value fed
        # back on itself (run pair20).
        valued_on = []
        began = time.perf_counter()
        # Of the rollout, the time spent waiting on the copies to step (the
        # rest is the AI working out its actions and the buffers): only in the rounds that say so
        # below, since a clock read in between makes the GPU wait for the next action's work.
        waited, timed = 0.0, update % 10 == 0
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
                if args.held_leg_noise:
                    walking = obs[:, PLACE].abs() > pair_near()
                    same = walking & was_walking & (acted % args.held_leg_noise != 0)
                    eps = torch.where(same[:, None] & leg_columns, held_legs, eps)
                    held_legs, was_walking, acted = eps, walking, acted + 1
                if args.held_kick_noise:
                    kicking = obs[:, KICK] > 0.5
                    into = torch.round(obs[:, AGE_SEEN] * MOVE_AGE_MOST / ACTION_SECONDS)
                    same = kicking & was_kicking & (into % args.held_kick_noise > 0.5)
                    eps = torch.where(same[:, None] & kick_columns, held_kick, eps)
                    held_kick, was_kicking = eps, kicking
                spread = spread_of(obs, actor.log_std, down_log_std)
                if fighter is not None:
                    its = learns(obs)
                    if args.guard_school and args.held_kick_noise:
                        # (By how long the other's kick is on its way, one try until it lands and another after.)
                        into = torch.round(copies.copies.k_age.flip(1).reshape(-1) / ACTION_SECONDS)
                        same = its[:, 0] & was_guarding & (into % args.held_kick_noise > 0.5)
                        eps = torch.where(same[:, None] & kick_columns, held_guard, eps)
                        held_guard, was_guarding = eps, its[:, 0]
                    if (args.block_school or args.fallen_school) and args.held_kick_noise:
                        # (One way of holding its arms, or of striking down, for so many actions, then another.)
                        blocked_for = torch.where(its[:, 0], blocked_for + 1, 0.0)
                        same = its[:, 0] & was_guarding & (blocked_for % args.held_kick_noise > 0.5)
                        eps = torch.where(same[:, None] & block_columns, held_guard, eps)
                        held_guard, was_guarding = eps, its[:, 0]
                    buf_its[t] = its[:, 0]
                    mean, spread = torch.where(its, mean, fighter(obs)), torch.where(its, spread, math.log(0.05))
                u = mean + spread.exp() * eps
                value = critic(x, obs)
            action = engine_action(torch.tanh(u))
            # The GPU's work finished before each clock reading, so that the time waiting on the
            # copies is theirs alone.
            if timed:
                torch.cuda.synchronize()
            asked = time.perf_counter()
            nxt, pay, fell, out, final, info = copies.step(action)
            if timed:
                torch.cuda.synchronize()
            waited += time.perf_counter() - asked
            buf_punches[t] = (info[:, INFO.index("punched")] > 0).float()
            logp = gaussian_log_prob(u, mean, spread, buf_punches[t])
            if args.fall_cost != 0.0:
                pay = pay - args.fall_cost * fell.float()
            # A try out of time is valued on from where it stopped: every row, without first asking
            # whether any ran out (which would wait on the GPU every action); `final` is zero where
            # none did.
            out_t = out & ~fell
            with torch.no_grad():
                valued = args.gamma * critic(norm(final), final) * out_t
                pay_t = pay + valued
                valued_on.append(valued.sum() / out_t.sum())  # nan where none ran out
            buf_obs[t], buf_u[t], buf_logp[t], buf_val[t], buf_mean[t] = obs, u, logp, value, mean
            buf_rew[t] = pay_t
            buf_done[t] = (fell | out).float()
            obs = nxt
            infos.append(info)
        samples += T * n
        with torch.no_grad():
            last_value = critic(norm(obs), obs)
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
        b_its, b_punches = buf_its.reshape(-1), buf_punches.reshape(-1)
        old_down_std = down_log_std.detach().clone()
        rolled = time.perf_counter()
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        total = b_obs.shape[0]
        size = total // args.minibatches
        kls = []
        for _ in range(args.epochs):
            order = torch.randperm(total, device=device)
            for k in range(args.minibatches):
                idx = order[k * size : (k + 1) * size]
                seen = b_obs[idx]
                x = norm(seen)
                mean = actor(x)
                spread = spread_of(seen, actor.log_std, down_log_std)
                logp = gaussian_log_prob(b_u[idx], mean, spread, b_punches[idx])
                ratio = (logp - b_logp[idx]).exp()
                a = b_adv[idx]
                its = b_its[idx].float()
                if fighter is not None:
                    many = its.sum().clamp(min=1.0)
                    middle = (a * its).sum() / many
                    a = its * (a - middle) / ((((a - middle) ** 2 * its).sum() / many).sqrt() + 1e-8)
                elif rises:
                    # The moments down and those up, each weighed among their own: a punch landing
                    # earns up to a hundred times what coming up off the floor does (as ReLoco
                    # weighs its robot's two routes, Fu et al. 2026).
                    down, weighed = is_down(seen)[:, 0].float(), torch.zeros_like(a)
                    for group in (1.0 - down, down):
                        many = group.sum().clamp(min=1.0)
                        middle = (a * group).sum() / many
                        wide = (((a - middle) ** 2 * group).sum() / many).sqrt()
                        weighed = weighed + group * (a - middle) / (wide + 1e-8)
                    a = weighed
                else:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                policy_loss = (torch.max(-a * ratio, -a * ratio.clamp(1 - 0.2, 1 + 0.2)) * its).sum() / its.sum().clamp(min=1.0)
                value_loss = (critic(x, seen) - b_ret[idx]).pow(2).mean()
                entropy = actor.log_std.sum()
                # Going on from an AI with a new critic: the critic alone
                # learns at first, so that its first guesses move nothing.
                learning = update >= args.actor_freeze
                loss = (policy_loss - args.entropy * entropy) * float(learning) + 1.0 * value_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(learned, 1.0)
                opt.step()
                with torch.no_grad():
                    # KL(old || new) between the two Gaussians, exactly.
                    new_spread = spread_of(seen, actor.log_std, down_log_std)
                    old_spread = spread_of(seen, old_log_std, old_down_std)
                    new_std, old_std = new_spread.exp(), old_spread.exp()
                    kl = new_spread - old_spread + (old_std**2 + (b_mean[idx] - actor(x)) ** 2) / (2 * new_std**2) - 0.5
                    kl = (kl * used(b_punches[idx])).sum(-1)
                    kl = ((kl * its).sum() / its.sum().clamp(min=1.0)).item()
                kls.append(kl)
                # The learning rate kept so that an update moves the AI about
                # as far as `--kl` says (rsl_rl's adaptive schedule).
                # (Kept as it is while the critic alone learns.)
                if learning and kl > args.kl * 2.0:
                    lr = max(1e-5, lr / 1.5)
                elif learning and kl < args.kl / 2.0 and kl > 0.0:
                    lr = min(1e-2, lr * 1.5)
                opt.param_groups[0]["lr"] = lr
        # The normaliser moves only between updates, so that each rollout's
        # actions and its update read what was seen alike; not at all with
        # `--rises` (the module's text).
        if not rises:
            norm.update(b_obs)
        timing = (rolled - began, time.perf_counter() - rolled)
        update += 1
        said = tally(torch.cat(infos))
        valued_on = [float(torch.stack(valued_on).nanmean())] if valued_on else []
        st = copies.stats()
        elapsed = time.perf_counter() - start
        tries = len(st["length"])
        falls = sum(st["fell"])
        fighter_minutes = T * n / 30.0 / 60.0
        speeds = [said[f"speed {move}"] for move in range(3)]
        row = [update, elapsed / 60, samples, samples / elapsed, float(buf_rew.mean()), float(np.mean(st["length"]) / 30) if tries else float("nan"),
               falls / fighter_minutes, said["task"], said["effort"], said["guard"],
               said["jump"], *speeds, float(actor.log_std.detach().exp().mean()), lr, float(np.mean(kls))]
        punched, landed, guarded = said["punched, all"], said["landed, all"], said["guard_hit, all"]
        row += [punched / fighter_minutes, landed / punched if punched else float("nan"), said["landing_speed landing"],
                said["proper, all"] / max(punched, 1.0)]
        row += [guarded / punched if punched else float("nan"), said["guard_hit_speed"]]
        row += [float(np.mean(valued_on)) if valued_on else float("nan")]
        row += [said["head_turn landing"], said["landing_weight landing"]]
        # How fast the whole body went with each step's key (`body_speed`), whatever pays the step.
        row += [said["body_speed 1"], said["body_speed 2"]]
        # How far the face was off the other past what the eyes turn, and the trunk, neck and legs
        # past nine tenths of the way to their stops (radians).
        row += [said["eyes"], said["ends"]]
        # How much of their time the fighters were down, how often one stood up again, and the
        # trial noise down on the floor (`--rises`).
        row += [said["down"], said["rose, all"] / fighter_minutes,
                float(down_log_std.detach().exp().mean()) if rises else float("nan")]
        # How much nearer than `pair_env.CROWDING_ROOM` the fighters stood, on average (centimetres).
        row += [said["crowd"] * 175.0]
        # And how far off its place each stood, up on its feet (`pair_env.PLACES`).
        row += [said["place_off up"] * 175.0]
        # And how fast its arms tired (`pair_env.TIRING`).
        row += [said["tiring up"]]
        # And how far off the way they point the fists flew as they landed (`pair_env.STRAIGHT`), degrees.
        row += [said["straight landing"]]
        # The kicks (`pair_env.KICKS`): how often, the share that lands, a landing's push (N s), speed and
        # height, how far out the leg goes, the share after which the kicker falls, or the one kicked, and the
        # energy (J) into his belly and chest, and below his belt, the share that hit him harder there, and the
        # push there (N s).
        kicked, kick_landed = said["kicked, all"], said["kick_landed, all"]
        row += [kicked / fighter_minutes, kick_landed / max(kicked, 1.0), said["kick_push"], said["kick_speed"], said["kick_up"],
                said["kick_out"], said["kick_fell, all"] / max(kicked, 1.0), said["kick_felled, all"] / max(kick_landed, 1.0),
                said["kick_hit"], said["kick_low"], said["low blows"], said["kick_foul"], said["kick_back"]]
        # How much of their time the fighters were hurt, and how often one fell by a blow (`pair_env.HURTS`).
        row += [said["hurt"], said["hurt_fell, all"] / fighter_minutes]
        # The block (`pair_env.BLOCKS`): how much of the time, how often it stops a punch, and how often one who blocks and one
        # who stands is hit on the head, and in the body hard enough to hurt; what the arms have left; how many punches
        # are the rear arm's; and the blows at a fighter who is down.
        row += [said["blocks"], said["blocked at one who blocks"], said["head hits at one who blocks"], said["head hits at one who stands"],
                said["body hits at one who blocks"], said["body hits at one who stands"], said["arms_left"], said["rear"],
                said["punched, down"] / fighter_minutes, said["landed, down"] / max(said["punched, down"], 1.0),
                said["kicked, down"] / fighter_minutes, said["kicks landed, down"] / max(said["kicked, down"], 1.0)]
        # How those walk whose players hold a step's key (`pair_env.HOLDER`).
        row += [said["walks"], said["went in"], said["went out"], said["went into him"]]
        writer.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
        log.flush()
        if update % 10 == 1:
            print(f"{elapsed / 60:5.1f} min, {samples:>10,} samples ({samples / elapsed:,.0f}/s): pay {row[4]:+.3f}, "
                  f"tries {row[5]:4.1f} s, falls {row[6]:5.2f}/fighter-min, task {row[7]:.2f}, effort {row[8]:.3f}, "
                  f"speeds stand {speeds[0]:+.2f} advance {speeds[1]:+.2f} retreat {speeds[2]:+.2f} m/s "
                  f"(the whole body {row[26]:+.2f} and {row[27]:+.2f}), "
                  f"noise {row[14]:.2f}, lr {lr:.1e}; punches {row[17]:.0f}/min landing {row[18]:.0%} at {row[19]:.1f} m/s, "
                  f"on the guard {row[21]:.0%} at {row[22]:.1f} m/s, head turned {row[24]:.1f} rad/s a landing "
                  f"({row[25]:.2f} kg behind the fist, flying {row[36]:.0f} deg off the way the arm points), "
                  f"proper {row[20]:.2f}, face off {np.degrees(row[28]):.0f} deg, past the joints' ends {row[29]:.2f} rad, too near by {row[33]:.1f} cm, off its place by {row[34]:.1f} cm, arms tiring {row[35]:.3f}; rollout {timing[0]:.2f} s ({waited:.2f} waiting on the copies), "
                  f"update {timing[1]:.2f} s"
                  + (f"; down {row[30]:.0%} of the time, up again {row[31]:.1f} times a fighter-minute, noise down "
                     f"{row[32]:.2f}" if rises else "")
                  + (f"; {row[37]:.1f} kicks a minute, {row[38]:.0%} landing with {row[45]:.0f} J ({row[46]:.0f} J and {row[48]:.0f} N s below the belt, {row[47]:.0%} of them low blows), {row[39]:.0f} N s at {row[40]:.1f} m/s, {row[41]:.2f} up, a foot "
                     f"{row[42]:.0%} of the way to him, both feet down {row[49]:.2f} s after the hit, the kicker falling in {row[43]:.0%}, the one kicked in {row[44]:.0%}" if args.kicks else "")
                  + (f"; hurt {row[50]:.0%} of the time, down by a blow {row[51]:.1f} times a fighter-minute" if args.hurts else "")
                  + (f"; BLOCKS {row[52]:.0%} of the time, stopping {row[53]:.0f} punches a minute of it, hit on the head {row[54]:.1f} times a minute (standing {row[55]:.1f}), "
                     f"in the body {row[56]:.1f} ({row[57]:.1f}), its arms at {row[58]:.0%}" if args.blocks else "")
                  + (f"; the rear arm throws {row[59]:.0%} of the punches" if args.one_punch else "")
                  + (f"; at one who is down {row[60]:.1f} punches a minute, {row[61]:.0%} landing, and {row[62]:.1f} kicks, {row[63]:.0%}" if args.hit_the_fallen else "")
                  + (f"; WALKS {row[64]:.0%} of the time, in at {row[65]:+.2f} m/s, out at {row[66]:+.2f}, into the other at {row[67]:+.2f}" if args.holders else ""), flush=True)
        if elapsed / 60 >= next_save:
            save(args.out / f"policy_{int(round(next_save))}.pt", actor, norm, args.folder, samples, elapsed / 60, critic, down_std)
            next_save += args.save_every
        while save_at and samples >= save_at[0]:
            save(args.out / f"policy_{save_at.pop(0) / 1e6:g}M.pt", actor, norm, args.folder, samples, elapsed / 60, critic, down_std)
    save(args.out / "policy.pt", actor, norm, args.folder, samples, (time.perf_counter() - start) / 60, critic, down_std)
    elapsed = time.perf_counter() - start
    rows, over = copies.copies.rows()
    (args.out / "summary.txt").write_text(
        f"PPO in the MuJoCo copy: {samples:,} samples in {elapsed / 60:.1f} minutes ({samples / elapsed:,.0f} a second), "
        f"{update} updates, {args.worlds} worlds of two fighters on the GPU, body varied: {not args.no_vary}; "
        f"the most constraint rows a world had {rows}, times one had more than the solver holds {over}.\n",
        encoding="utf-8",
    )
    print(f"done: {samples:,} samples in {elapsed / 60:.1f} min -> {args.out / 'policy.pt'}")


if __name__ == "__main__":
    main()
