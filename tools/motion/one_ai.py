"""One AI for all of the side-view fighter's moves, never held to a recorded
motion (`train.py --one-ai`; the user's rule, 2026-12-04: recordings may
teach the AI how a person moves, as a style it is scored on, but nothing
holds it to a recorded pose or to a band around one).

The engine (`train_env --pairs --one-ai`, `rp::training::MOVES`,
`src/simulation/one_ai.rs`) plays pairs of fighters in the game's own world;
the AI sees each fighter's own body, the move the player wants, how long ago
that move began, and where the other's jaw is, and aims each joint anywhere
in its range. Its reward is half what the move is for (the engine's: still
in the guard, going forward or back at a walk, a punch landing on the head)
and half how much its motion looks like a person's, as a judge scores it
(`Judge`, after Peng et al. 2021, "AMP: Adversarial Motion Priors for
Stylized Physics-Based Character Control"): a small network that learns to
tell what the recordings did over each thirtieth of a second from what the
fighters do, each told the move, and pays the AI by how much its motion
passes for the recordings'. A fall ends a fighter's try as a failure; there
is no stray limit and no tracking of a recording.

It starts from the five AIs of one move each (`--teacher RUN\\ais`): first it
copies what they do (behaviour cloning, the teachers moving the fighters),
then copies them again where it goes itself (DAgger: Ross, Gordon and
Bagnell 2011), so it begins about as good as they are; then it practises on
its own by XQC (`xqc.py`), its critics learning the new reward first with
its actions held (`--actor-freeze`). `--init RUN` goes on from an earlier
one-AI run, its networks, buffer and judge.

Newer methods checked first (the project's rule), 2026-12-04: ADD (Zhang et
al., SIGGRAPH Asia 2025) learns to imitate a clip's motion exactly, which
holds the AI to the recording; SMP (Mu et al., SIGGRAPH 2026, score-matching
motion priors) scores style by a motion diffusion model trained first, made
to be reused across many styles and tasks; with five short recordings, AMP's
judge, learned beside the AI, is the smaller step, and SMP the next if the
style looks wrong.
"""

from __future__ import annotations

import collections
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# The one AI's moves, in the order the engine names them (`rp::training::MOVES`).
MOVES = ["stand", "advance", "retreat", "jab", "cross"]
# The spread of its actions it is copied with, before the tanh (std 0.03).
COPY_LOG_STD = -3.5
# How much each joint's jitter counts in copying with --copy-smooth, in the
# order the AI turns them (`profile::Hinge::ALL`, then the toes): the trunk
# most, the neck and head as much as a third of it, the arms, legs and toes a
# thirtieth (a punch moves the arms fast, and balance needs the legs' quick
# corrections). Copied plainly, the one AI's trunk wobbled 36 times as much
# as the recorded person's, its neck and head and arms about 3 times, its
# legs about as much (`ai_fighters::tests::print_punch_reach_and_shake`);
# with the arms weighed half as much as the trunk, the jab's reach fell from
# 0.84 of the arm's length to 0.76 (run one_smooth).
JITTER_WEIGHTS = np.array(
    [3.0, 3.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], np.float32
)
# Where each side's shoulder, elbow and wrist are among the AI's aims
# (`profile::Hinge::ALL`): the lead's, then the rear's.
ARM_AIMS = ([4, 5, 6], [10, 11, 12])
# Where a punch's clock starts as its key is pressed and how long its fist
# goes out at most, in seconds (`one_ai::PUNCH_CLOCK_START`,
# `ai_fighters::PUNCH_OUT_MOST`), and the move age the AI's reading of it is
# a share of (`one_ai::MOVE_AGE_MOST`).
PUNCH_CLOCK_START, PUNCH_OUT_MOST, MOVE_AGE_MOST = 0.3, 0.35, 2.0
# How long a punch's fist takes back at most, in seconds
# (`ai_fighters::PUNCH_BACK_MOST`).
PUNCH_BACK_MOST = 0.5
# The recorded person's shake in each joint group (arms, trunk, neck and
# head, legs): the root mean square of a joint's turn's second difference
# from one thirtieth of a second to the next, in radians
# (`print_punch_reach_and_shake`: 2.96, 0.11, 0.76 and 6.37 degrees); and
# each pose joint's group, in the order the AI turns them
# (`profile::Hinge::ALL`).
RECORDED_SHAKE = np.radians([2.96, 0.11, 0.76, 6.37])
SHAKE_GROUP = np.array([1, 1, 2, 2, 0, 0, 0, 3, 3, 3, 0, 0, 0, 3, 3, 3])


class ShakePrice:
    """A price on shaking (`--shake-cost`, the user's choice, 2026-12-06):
    each action's reward less the price times how much the fighter's joints
    wobbled over it: each pose joint's second difference of its turn, from
    the action before's start to the next action's, in units of the recorded
    person's shake for its group (the shake the Fighter AI plan's target
    counts, at most twice the recorded person's), averaged over the joints.
    The punching arm is free from the key until its fist is back, so that a
    punch can be as fast as the arm throws it. It is a price, not a hold:
    the AI may shake when shaking pays. With nothing restraining it, the
    AI's aims, played without noise, jumped 6 to 8 times as far from one
    action to the next as run counted's and its joints' speeds changed 3 to
    5 times as much (run free15's practice), and in random fights its trunk
    shook 71 times the recorded person's (run counted 12). A cost on the
    joints' accelerations is how legged robots are kept from jittering
    (Rudin et al. 2021, "Learning to Walk in Minutes Using Massively
    Parallel Deep Reinforcement Learning")."""

    def __init__(self, n: int, obs_size: int, act: int, last_action: bool, cost: float):
        # Where the jab's and the cross's flags and the move's age are among
        # what the AI sees (`one_ai::free_observation`), and its joints'
        # turns (after the hips' height and speeds and the two leans).
        seen = obs_size - (act if last_action else 0)
        self.jab, self.cross, self.age = seen - 6, seen - 5, seen - 4
        self.turns = slice(5, 5 + len(SHAKE_GROUP))
        self.cost = cost
        self.scale = (1.0 / RECORDED_SHAKE[SHAKE_GROUP]).astype(np.float32)
        self.free_until = (PUNCH_CLOCK_START + PUNCH_OUT_MOST + PUNCH_BACK_MOST) / MOVE_AGE_MOST
        # Each fighter's turns at its last action's start, if that action
        # was in the same try.
        self.before = np.zeros((n, len(SHAKE_GROUP)), np.float32)
        self.known = np.zeros(n, bool)
        # For the summary: the price taken, and each group's shake.
        self.taken, self.priced = 0.0, 0
        self.sums = np.zeros(4)
        self.counts = np.zeros(4)

    def price(self, obs: np.ndarray, seen: np.ndarray, acted: np.ndarray, ended: np.ndarray, part: slice = slice(None)) -> np.ndarray:
        """Each fighter's price for the action it took at `obs`, its turns
        at the next action's start in `seen`: 0 where the action before was
        not in the same try, or this one ended it. The fighters are those of
        `part` (a group's, `--groups`; all of them if not given)."""
        now = obs[:, self.turns]
        second = seen[:, self.turns] - 2.0 * now + self.before[part]
        times = np.abs(second) * self.scale
        weight = np.ones_like(times)
        punching = (obs[:, self.jab] > 0.5) | (obs[:, self.cross] > 0.5)
        free = punching & (obs[:, self.age] < self.free_until)
        for i in np.nonzero(free)[0]:
            weight[i, ARM_AIMS[int(obs[i, self.cross] > 0.5)]] = 0.0
        valid = acted & self.known[part] & (ended == 0)
        shake = (times * weight).sum(1) / weight.sum(1)
        price = np.where(valid, self.cost * shake, 0.0).astype(np.float32)
        for group in range(4):
            joints = SHAKE_GROUP == group
            mask = valid[:, None] & (weight[:, joints] > 0)
            self.sums[group] += float((second[:, joints] ** 2 * mask).sum())
            self.counts[group] += float(mask.sum())
        self.taken += float(price.sum())
        self.priced += int(valid.sum())
        self.before[part] = np.where(acted[:, None], now, self.before[part])
        self.known[part] = acted & (ended == 0)
        return price

    def summary(self) -> str:
        times = np.sqrt(self.sums / np.maximum(self.counts, 1)) / RECORDED_SHAKE
        return (
            f"Shaking priced at {self.cost:g}: each action paid {self.taken / max(self.priced, 1):.3f} on average; in practice the joints shook "
            + ", ".join(f"{name} {time:.1f}" for name, time in zip(["arms", "trunk", "neck and head", "legs"], times))
            + " times the recorded person's (the punching arm left out while it punched)."
        )


class BoldPunches:
    """Some punches thrown boldly in practice (`--bold-punches`): at a
    punch's first action, a share of them have the punching arm's shoulder,
    elbow and wrist aimed anywhere in their ranges, drawn at random and held
    while the fist goes out (`PUNCH_OUT_MOST`), the AI aiming the rest of the
    body; it learns from what they do as from its own actions. Its own tries
    spread 1 to 6% of a joint's range around its aims, fresh every thirtieth
    of a second, and never came near the punch the body can throw, its elbow
    70% of the elbow's range away (run counted's buffer: the farthest try a
    fifth of the way there for the jab, two fifths for the cross), so its
    critics valued that punch below its own. A random action held for a while
    explores much farther than fresh noise every step (Dabney et al. 2021,
    "Temporally-Extended epsilon-Greedy Exploration"; Eberhard et al. 2023,
    "Pink Noise Is All You Need")."""

    def __init__(self, n: int, obs_size: int, act: int, last_action: bool, share: float, seed: int):
        # Where the jab's and the cross's flags and the move's age are among
        # what the AI sees (`one_ai::free_observation`): before where the
        # other's jaw is (3 numbers) and its own last action, if it sees it.
        seen = obs_size - (act if last_action else 0)
        self.jab, self.cross, self.age = seen - 6, seen - 5, seen - 4
        self.share = share
        self.rng = np.random.default_rng(seed)
        self.first = PUNCH_CLOCK_START / MOVE_AGE_MOST
        self.last = (PUNCH_CLOCK_START + PUNCH_OUT_MOST) / MOVE_AGE_MOST
        # Each fighter's bold aims and the arm they are for (-1: none), and
        # the age its punch read at its last action (-1: not punching).
        self.aims = np.zeros((n, 3), np.float32)
        self.side = np.full(n, -1)
        self.before = np.full(n, -1.0, np.float32)
        self.going_out = np.zeros(n, bool)
        self.punches, self.bold = 0, 0
        # The rewards of the actions of punches going out, bold and not.
        self.paid = {True: [0.0, 0], False: [0.0, 0]}

    def apply(self, obs: np.ndarray, action: np.ndarray, part: slice = slice(None)) -> np.ndarray:
        """`action`, the bold punches' arm aims in place of the AI's, for
        the fighters of `part` (a group's, `--groups`; all if not given)."""
        jab, cross = obs[:, self.jab] > 0.5, obs[:, self.cross] > 0.5
        age = obs[:, self.age]
        punching = jab | cross
        # Views of the group's rows: what is written to them stays.
        side, aims = self.side[part], self.aims[part]
        new = punching & (age <= self.first + 1e-3) & (np.abs(self.before[part] - age) > 1e-4)
        self.before[part] = np.where(punching, age, -1.0).astype(np.float32)
        for i in np.nonzero(new)[0]:
            self.punches += 1
            if self.rng.random() < self.share:
                side[i] = int(cross[i])
                aims[i] = self.rng.uniform(-1.0, 1.0, 3)
                self.bold += 1
            else:
                side[i] = -1
        same = np.where(side == 1, cross, jab)
        side[~((side >= 0) & same & (age < self.last))] = -1
        self.going_out[part] = punching & (age < self.last)
        action = action.copy()
        for i in np.nonzero(side >= 0)[0]:
            action[i, ARM_AIMS[side[i]]] = aims[i]
        return action

    def paid_for(self, reward: np.ndarray, acted: np.ndarray, part: slice = slice(None)) -> None:
        """Keeps the rewards of the actions of punches going out, bold and
        not, of the fighters of `part`."""
        for bold in (True, False):
            who = self.going_out[part] & acted & ((self.side[part] >= 0) == bold)
            self.paid[bold][0] += float(reward[who].sum())
            self.paid[bold][1] += int(who.sum())

    def summary(self) -> str:
        mean = lambda bold: self.paid[bold][0] / max(self.paid[bold][1], 1)
        return (
            f"{self.bold:,} of {self.punches:,} punches thrown boldly, the punching arm aimed at random and held while the fist went out; "
            f"their actions going out paid {mean(True):.3f} on average, the AI's own punches' {mean(False):.3f}."
        )


# Where the legs' and the toes' aims are in the one AI's action
# (`profile::Hinge::ALL`: lower back, middle back, neck, head, then each
# side's shoulder, elbow, wrist, hip, knee, ankle, the lead's first; then the
# toes' two places and the trunk's two turns, `one_ai::free_action_size`).
LEG_AIMS = [7, 8, 9, 13, 14, 15]
TOE_AIMS = [16, 17]
TRUNK_AIMS = [0, 1, 18, 19]
# How long one of the AI's actions lasts: `training::STEPS_PER_ACTION` (2)
# steps of a sixtieth of a second.
ACTION_SECONDS = 1.0 / 30.0
# How long a try of practice lasts when it fights on after a fall, in
# seconds, without `--max-try` (`pairs.rs`, `FIGHT_ON_TRY`).
FIGHT_ON_TRY = 20.0
# XQC's own values (its code's `conf/agent/base_agent.yaml` and `xqc.yaml`,
# the paper's Table 1), which a run's summary sets its own beside.
XQC_ACTOR_RATE = 3e-4
XQC_ENTROPY_PER_ACTION = -0.5


def xqc_discount(max_try: float | None) -> tuple[float, int]:
    """XQC's discount for the one AI's tries (`xqc/utils.py`,
    `get_discount`): 1 - 5 / T clipped to 0.95-0.995, T the try's length in
    actions (20 s at 30 a second: 0.992), with the try's length in
    actions. The default was 0.975, XQC's for the per-move clips of about
    200 actions, never brought over to the one AI's 600 (2026-12-08
    review)."""
    actions = max(1, round((max_try or FIGHT_ON_TRY) / ACTION_SECONDS))
    return min(max(1.0 - 5.0 / actions, 0.95), 0.995), actions


def aim_smoothing(args, obs_size: int, act: int) -> dict:
    """What `xqc.Learner` needs to teach the one AI smooth aims
    (`--aim-smooth`), as keyword arguments (none without it): each joint's
    weight, the legs at `--aim-smooth-legs` of it and the toes' unread places
    none; the punching arm free while its punch is under way and every joint
    free on the first `--aim-smooth-key` actions after a key, so that a key
    is answered as fast as without it; and with `--aim-smooth-order 2`
    (Grad-CAPS) the zigzag over three moments priced, else the change over
    two (CAPS). It changes only how the AI learns: the game plays the AI's
    aims as they come, with no filter and no delay. A shaking AI's aims
    jumped by a fresh 25 degrees at the lead hip each action, half of that
    change faster than 15 a second, which the body barely follows: the
    muscles' slowness hid the jumps from the reward rather than costing them
    (Seyde et al. 2021: Gaussian policies converge to bang-bang control,
    which the body's slow dynamics filter), so only a price on the aims
    themselves teaches the AI not to send them."""
    if not args.aim_smooth:
        return {}
    weights = np.full(act, args.aim_smooth, np.float32)
    weights[LEG_AIMS] *= args.aim_smooth_legs
    weights[[place for place in TOE_AIMS if place < act]] = 0.0
    seen = obs_size - (act if args.last_action else 0)
    free = {
        "jab": seen - 6,
        "cross": seen - 5,
        "age": seen - 4,
        "free_until": (PUNCH_CLOCK_START + PUNCH_OUT_MOST + PUNCH_BACK_MOST) / MOVE_AGE_MOST,
        "arms": ARM_AIMS,
        "punch_start": PUNCH_CLOCK_START / MOVE_AGE_MOST,
        "key_free": (args.aim_smooth_key + 0.5) * ACTION_SECONDS / MOVE_AGE_MOST,
        # The trunk (its two joints and its two turns) and the legs, which
        # drive a punch, at `--aim-smooth-punch-body` of their weight while
        # the punch goes out (`xqc.Learner.punch_body`).
        "body": [place for place in TRUNK_AIMS + LEG_AIMS if place < act],
        "body_share": args.aim_smooth_punch_body,
        "body_until": (PUNCH_CLOCK_START + PUNCH_OUT_MOST) / MOVE_AGE_MOST,
        # How far an aim goes one way over three moments before it counts
        # as a move rather than a zigzag (`xqc.Learner.zigzag_price`).
        "scale": args.aim_smooth_scale,
    }
    return {"smooth": weights, "smooth_free": free, "smooth_second": args.aim_smooth_order == 2}


class Moments:
    """Each fighter's moment before the one it acts from, for the smoothing
    over three moments in a row (`--aim-smooth-order 2`): the moment it last
    acted from, known while the moment that action led to is the one it acts
    from now, so that a fall, a fighter got up, a new try, or an action not
    taken breaks the chain."""

    def __init__(self, n: int, obs_size: int):
        self.last = np.zeros((n, obs_size), np.float32)
        self.led_to = np.full((n, obs_size), np.nan, np.float32)
        self.known, self.asked = 0, 0

    def before(self, fighters: np.ndarray, now: np.ndarray, after: np.ndarray):
        """The moment before each of `fighters`, who act from `now` and come
        to `after`, and 1 where it is known (else `now` itself, unused)."""
        now = np.asarray(now, np.float32)
        known = np.all(self.led_to[fighters] == now, axis=1)
        before = np.where(known[:, None], self.last[fighters], now)
        self.last[fighters] = now
        self.led_to[fighters] = np.asarray(after, np.float32)
        self.known += int(known.sum())
        self.asked += len(known)
        return before, known.astype(np.float32)


# What the one AI sees last before its own last action
# (`one_ai::free_observation`): its move (stand, advance, retreat, jab, cross),
# the move's age, and the other fighter (there, its jaw forward and up).
KEY_AND_OTHER_SEEN = 9


def lcp_free_inputs(args, seen_size: int, act: int):
    """The places in what the AI sees that `--lcp` leaves out with
    `--lcp-free-keys`: its key and move and the other fighter, so that the
    price calms its answers to its own body (the readings that carried 86%
    of fixed20's biggest zigzags, the key and move 2%, `action_feedback.py`)
    and it still answers a key at once (`--lcp 0.05` on every input slowed
    the cross, run lcp_off, 2026-12-06); None without it."""
    if not args.lcp_free_keys:
        return None
    if any(setting.replace(" ", "") == "ai_targets=true" for setting in args.set):
        raise SystemExit("--lcp-free-keys does not know where a move list's targets sit in what the AI sees")
    fight = seen_size - (act if args.last_action else 0)
    return list(range(fight - KEY_AND_OTHER_SEEN, fight))


def aim_smoothing_line(args, moments) -> str:
    """The summary's line for `--aim-smooth` (`moments` the run's `Moments`,
    None for the change over two)."""
    order = (
        f"the zigzag over three moments in a row (Grad-CAPS, a move one way counted from {args.aim_smooth_scale:g} action units)"
        if moments is not None
        else "the change over two (CAPS)"
    )
    known = f", the moment before known for {moments.known / max(moments.asked, 1):.0%} of samples" if moments is not None else ""
    body = (
        f", the trunk and the legs at {args.aim_smooth_punch_body:g} of their weight while a punch went out"
        if args.aim_smooth_punch_body != 1.0
        else ""
    )
    keys = (
        "no joint free after a key"
        if args.aim_smooth_key < 0
        else f"every joint free for the first jump after a key and {args.aim_smooth_key} actions more"
    )
    return (
        f"The AI's own aims taught to be smooth at {args.aim_smooth:g}, the legs at {args.aim_smooth_legs:g} of that: {order}, "
        f"the punching arm free while it punched{body}, and {keys}{known}."
    )


def windows_of(rows: np.ndarray, moves: np.ndarray, window: int) -> np.ndarray:
    """Each row of `rows` (what a recording did over a thirtieth of a second,
    `amp_reference`, every move's rows in their order) with the `window - 1`
    before it of the same move, oldest first, the first of a move repeated
    where it has fewer before it: as `Windows` gives the fighters'."""
    out = np.empty((len(rows), window * rows.shape[1]), np.float32)
    start = 0
    for at in range(len(rows)):
        if at > 0 and moves[at] != moves[at - 1]:
            start = at
        picks = [max(start, at - (window - 1) + k) for k in range(window)]
        out[at] = rows[picks].reshape(-1)
    return out


class Windows:
    """What each fighter did over its last `window` actions in one move and
    one try, oldest first, the first repeated until there are that many
    (`windows_of` for the recordings): the judge sees a shake, which one
    action alone cannot show (the Fighter AI plan, step 3)."""

    def __init__(self, fighters: int, window: int):
        self.window = window
        self.rows = [collections.deque(maxlen=window) for _ in range(fighters)]
        self.moves = [-1] * fighters

    def add(self, rows: np.ndarray, moves: np.ndarray, acted=None, first: int = 0) -> np.ndarray:
        """Each fighter's last `window` actions with this one added, for
        those that `acted` (all if None); a fighter that took no action
        (down, `--fight-on`) keeps its history and gives zeros. `rows` are
        the fighters' from `first` on (a group's, `--groups`)."""
        out = np.zeros((len(rows), self.window * rows.shape[1]), np.float32)
        for i, (row, move) in enumerate(zip(rows, moves)):
            if acted is not None and not acted[i]:
                continue
            fighter = first + i
            if self.moves[fighter] != move:
                self.rows[fighter].clear()
                self.moves[fighter] = int(move)
            self.rows[fighter].append(row)
            seen = list(self.rows[fighter])
            out[i] = np.concatenate([seen[0]] * (self.window - len(seen)) + seen)
        return out

    def end(self, fighter: int) -> None:
        """Fighter `fighter`'s try ended: its next action begins afresh."""
        self.rows[fighter].clear()
        self.moves[fighter] = -1


class Judge:
    """AMP's discriminator: scores what a body did over its last `window`
    actions, told its move, as a recording's (1) or the AI's (-1), least
    squares, with a gradient penalty on the recordings' (Peng et al. 2021,
    weight 10); the AI is paid max(0, 1 - (score - 1)^2 / 4)."""

    def __init__(self, features: int, reference: np.ndarray, reference_moves: np.ndarray, device, fakes: int = 200_000, window: int = 1):
        self.device = device
        self.window = window
        self.features = features * window
        mean = reference.mean(0)
        # A feature the recordings barely change is scaled as if it changed
        # some, so that any change of it by the AI does not stand out alone.
        spread = np.maximum(reference.std(0), 0.05)
        self.mean = torch.as_tensor(np.tile(mean, window), dtype=torch.float32, device=device)
        self.spread = torch.as_tensor(np.tile(spread, window), dtype=torch.float32, device=device)
        self.real = self._inputs(windows_of(reference, reference_moves, window), reference_moves)
        self.net = nn.Sequential(
            nn.Linear(self.features + len(MOVES), 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)
        ).to(device)
        # Learning at 1e-4 with a penalty of 5, two updates a step, it told
        # the copied AI's motion from the recordings' at once (scores 0.97
        # and -0.95), and paid it 0.1 for style, too little to steer by
        # (run one1).
        self.opt = torch.optim.Adam(self.net.parameters(), lr=2e-5)
        self.fakes = collections.deque(maxlen=fakes)
        self.last = {"real": 0.0, "fake": 0.0}

    def _inputs(self, features: np.ndarray, moves: np.ndarray) -> torch.Tensor:
        x = (torch.as_tensor(features, dtype=torch.float32, device=self.device) - self.mean) / self.spread
        hot = torch.zeros(len(moves), len(MOVES), device=self.device)
        hot[torch.arange(len(moves), device=self.device), torch.as_tensor(moves, dtype=torch.long, device=self.device)] = 1.0
        return torch.cat([x, hot], 1)

    @torch.no_grad()
    def reward(self, features: np.ndarray, moves: np.ndarray) -> np.ndarray:
        """How much each action looks like the recordings of its move."""
        score = self.net(self._inputs(features, moves)).squeeze(1)
        return torch.clamp(1.0 - 0.25 * (score - 1.0) ** 2, min=0.0).cpu().numpy()

    def remember(self, features: np.ndarray, moves: np.ndarray) -> None:
        for row, move in zip(features, moves):
            self.fakes.append((row, int(move)))

    def update(self, batch: int = 256) -> None:
        if len(self.fakes) < batch:
            return
        real = self.real[torch.randint(len(self.real), (batch,), device=self.device)]
        picked = [self.fakes[i] for i in np.random.randint(len(self.fakes), size=batch)]
        fake = self._inputs(np.stack([row for row, _ in picked]), np.array([move for _, move in picked]))
        real.requires_grad_(True)
        real_score = self.net(real)
        fake_score = self.net(fake)
        grad = torch.autograd.grad(real_score.sum(), real, create_graph=True)[0]
        loss = ((real_score - 1.0) ** 2).mean() + ((fake_score + 1.0) ** 2).mean() + 10.0 * (grad**2).sum(1).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last = {"real": float(real_score.mean()), "fake": float(fake_score.mean())}

    def state(self) -> dict:
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict()}

    def load(self, state: dict) -> None:
        """Goes on from a saved judge; one that saw fewer actions (`window`)
        sees the newest of its window as it saw its one, the actions before
        entering at zero weight, so that it judges as it did until it learns
        to use them (its optimiser then starts afresh)."""
        first = state["net"]["0.weight"]
        if first.shape[1] == self.features + len(MOVES):
            self.net.load_state_dict(state["net"])
            self.opt.load_state_dict(state["opt"])
            return
        seen = first.shape[1] - len(MOVES)
        grown = dict(state["net"])
        weight = torch.zeros(first.shape[0], self.features + len(MOVES), dtype=first.dtype)
        weight[:, self.features - seen : self.features] = first[:, :seen]
        weight[:, self.features :] = first[:, seen:]
        grown["0.weight"] = weight
        self.net.load_state_dict(grown)


def fit_actor(
    learner, x: np.ndarray, y: np.ndarray, epochs: int, batch: int = 512, lr: float = 1e-3, fighters: int = 0, smooth: float = 0.0
) -> float:
    """The learner's actor taught to act as `y` says for what it sees in `x`
    (behaviour cloning: least squares on its actions without noise, and its
    noise drawn toward `COPY_LOG_STD`), keeping XQC's unit-length weights;
    gives the last epoch's mean error. With `smooth`, `x` holds `fighters`
    fighters a step, step after step as they played, and its actions over
    three steps running in a row are also taught not to jitter: the square
    of their second difference, each joint weighed by `JITTER_WEIGHTS`, so
    that a fast, smooth move such as a punch costs nothing."""
    import xqc

    actors = learner.actors
    opt = torch.optim.Adam(actors.parameters(), lr=lr)
    device = learner.device
    inputs = torch.as_tensor(x, dtype=torch.float32, device=device)
    wanted = torch.as_tensor(np.clip(y, -0.999, 0.999), dtype=torch.float32, device=device)
    weights = torch.as_tensor(JITTER_WEIGHTS[: wanted.shape[1]], device=device)
    # The first of each three steps in a row, by its place in `x`.
    firsts = len(inputs) - 2 * fighters if smooth and fighters else 0
    actors.train()
    error = 0.0
    for _ in range(epochs):
        order = torch.randperm(len(inputs), device=device)
        total, count = 0.0, 0
        for start in range(0, len(inputs), batch):
            pick = order[start : start + batch]
            if len(pick) < 2:
                continue
            mean, log_std = actors(inputs[pick].unsqueeze(0))
            off = ((torch.tanh(mean[0]) - wanted[pick]) ** 2).mean()
            loss = off + 0.01 * ((log_std[0] - COPY_LOG_STD) ** 2).mean()
            if firsts > 0:
                first = torch.randint(firsts, (len(pick),), device=device)
                three = torch.cat([inputs[first], inputs[first + fighters], inputs[first + 2 * fighters]])
                acted = torch.tanh(actors(three.unsqueeze(0))[0][0]).view(3, len(pick), -1)
                jitter = acted[0] - 2.0 * acted[1] + acted[2]
                loss = loss + smooth * (weights * jitter**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            xqc.project_weights(actors)
            total += off.item() * len(pick)
            count += len(pick)
        error = total / max(count, 1)
    return error


def practice_fields(engine) -> dict:
    """How the practice went since the engine was last asked (`P`)."""
    parts = engine.practice_line().split()[1:]
    return dict(part.split("=", 1) for part in parts)


def copy_teachers(engine, learner, samples: int, rounds: int, epochs: int, log, smooth: float = 0.0, student_first: bool = False) -> list:
    """The one AI copies the moves' own AIs: in the first round they move
    the fighters (unless `student_first`, for an AI already copied), in
    each later one the AI does and they say what they would have done
    (DAgger), all its examples kept, the engine never started again between
    rounds, so that every fighter's examples run step after step
    (`fit_actor`'s `smooth`); gives a line a round."""
    n = engine.envs
    xs, ys = [], []
    lines = []
    obs, _ = engine.reset()
    labels = engine.labels
    per_round = max(samples // rounds, n)
    practice_fields(engine)
    for round_ in range(rounds):
        started = time.perf_counter()
        for _ in range(per_round // n):
            xs.append(obs.copy())
            ys.append(labels.copy())
            if round_ == 0 and not student_first:
                action = labels
            else:
                action = learner.act(obs, np.zeros(n, np.int64), deterministic=True)
            obs, _, _, _, _ = engine.step(np.clip(action, -1, 1))
            labels = engine.labels
        went = practice_fields(engine)
        error = fit_actor(learner, np.concatenate(xs), np.concatenate(ys), epochs, fighters=n, smooth=smooth)
        who = "the moves' own AIs moving the fighters" if round_ == 0 and not student_first else "the one AI moving them"
        line = (
            f"copying, round {round_ + 1}: {len(xs) * n:,} examples, error {error:.4f} after {epochs} epochs; "
            f"while gathering ({who}): falls {float(went['falls_a_minute']):.2f}, "
            f"punches landing on a head {float(went['head_hits_a_minute']):.1f} a fighter-minute; "
            f"{time.perf_counter() - started:.0f} s"
        )
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        lines.append(line)
    return lines


def pay_lines(args) -> str:
    """How the run paid and charged its fighters in practice, a `NAME=VALUE`
    a line (`RUN/ais/pay.txt`, beside its `settings.txt`): the check-up pays
    its punch tries the same way (`diagnosis.rs`, `ai_pay`), where it had
    paid every run the way runs were paid before `--landing-pay`."""
    pay = {
        "blow_cost": args.blow_cost,
        "effort_cost": args.effort_cost,
        "punch_effort_free": args.punch_effort_free,
        "hard_hit_pay": args.hard_hit_pay,
        "landing_pay": args.landing_pay,
        "force_rate_cost": args.force_rate_cost,
        "punch_effort_others": float(args.punch_effort_others),
        "guard_cost": args.guard_cost,
        "unasked_punch_cost": args.unasked_punch_cost,
        "proper_punch_pay": args.proper_punch_pay,
        "target_pay": args.target_pay,
        "target_tail": args.target_tail,
        "target_hips": args.target_hips,
        "target_help": args.target_help,
    }
    return "".join(f"{name}={value:g}\n" for name, value in pay.items())


def run_done(args, seconds: float, samples: int) -> float:
    """How far through its length a run is, 0 to 1: by `--stop-samples` when
    given, so that runs on a PC shared with other work learn from the same
    number of samples and can be set side by side (a run of minutes gathers
    fewer when the engine waits for the cores), else by `--minutes`."""
    if args.stop_samples > 0:
        return min(1.0, samples / args.stop_samples)
    return min(1.0, seconds / max(args.minutes * 60, 1e-9))


def set_decayed_rates(learner: xqc.Learner, actor_rate: float, done: float) -> None:
    """XQC's linear learning-rate decay to a tenth (its config's `lr_end`),
    `done` of the way through (0 to 1), kept in the learner so that a later
    run can go on from it (`--lr-decay-carry`). The critics' rate follows it
    in full. The actor's and the temperature's optimisers in XQC's code
    count only the updates they make, every third (`POLICY_DELAY`), so their
    schedules are a third of the way through when the critics' ends, at
    0.7 of their rate; ours took them to a tenth (2026-12-08 review)."""
    import xqc

    learner.decay_done = done
    critic_left = 1.0 - 0.9 * done
    actor_left = 1.0 - 0.9 * done / xqc.POLICY_DELAY
    learner.set_rates(critic=xqc.LR * critic_left, actor=actor_rate * actor_left, alpha=xqc.LR * actor_left)


def learner_line(args, gamma: float, decay_done: float) -> str:
    """The summary's line on the learner: each setting beside XQC's own, and
    every difference from XQC's recipe named, so that a run that drifts
    from it shows it (the defaults had kept settings the user removed on
    2026-12-06, and the discount was the per-move clips', 2026-12-08)."""
    xqc_gamma, actions = xqc_discount(args.max_try)
    anchored = args.anchor > 0 or (args.arm_anchor or 0) > 0
    rates = (
        f"decaying linearly to a tenth over {'the runs together, ' + format(decay_done, '.0%') + ' of the way by now' if args.lr_decay_carry else 'the run'}, "
        "the actor's and the temperature's at a third of that pace (XQC's code)"
        if args.lr_decay
        else "constant"
    )
    differences = [
        text
        for wrong, text in (
            (abs(gamma - xqc_gamma) > 5e-4, f"discount {gamma:g} (XQC's rule gives {xqc_gamma:.3f} for tries of {actions} actions)"),
            (not args.lr_decay, "no learning-rate decay"),
            (args.bounded_scale, "SimbaV2's bounded reward scale"),
            (abs(args.actor_rate - XQC_ACTOR_RATE) > 1e-12, f"actor rate {args.actor_rate:g} (XQC {XQC_ACTOR_RATE:g})"),
            (abs(args.entropy_per_action - XQC_ENTROPY_PER_ACTION) > 1e-9, f"entropy {args.entropy_per_action:g} an action (XQC {XQC_ENTROPY_PER_ACTION:g})"),
            (anchored, "an anchor on its actions (XQC has none)"),
            (
                getattr(args, "critic_inputs", False),
                "the critics also see what the AI does not, the floor's push on its feet and the other fighter's hips, fists, lean and move "
                "(an asymmetric actor-critic, Pinto et al. 2017; XQC's critics see what its actor sees)",
            ),
        )
        if wrong
    ]
    return (
        f"The learner against XQC's recipe: discount {gamma:g}; learning rates {rates}; "
        f"rewards scaled by {'the larger of the return spread and the largest return over the top atom (SimbaV2)' if args.bounded_scale else 'the return spread (XQC)'}; "
        f"batch {args.batch} and {args.utd:g} update{'s' if args.utd != 1 else ''} a sample (XQC 256 and 2; 128 learns as well, its Figure 10; one, the user's choice of 2026-12-04). "
        + (f"Differs from XQC's own: {'; '.join(differences)}." if differences else "Otherwise as XQC's own.")
    )


def train(args, Engine, warm_start, export_policy, gamma: float) -> None:
    """Trains the one AI (`train.py --one-ai`): copies the teachers, then
    practises by XQC with the judge's style reward, for --minutes."""
    import xqc

    device = torch.device(args.device)
    began = time.perf_counter()
    engine = Engine(
        args.envs,
        args.threads,
        ["stand"],
        args.assist,
        args.set,
        args.width,
        seed=args.seed,
        max_try=args.max_try,
        pairs=True,
        one_ai=True,
        teacher=args.teacher,
        last_action=args.last_action,
        critic_inputs=args.critic_inputs,
        fight_on=args.fight_on,
        blow_cost=args.blow_cost,
        effort_cost=args.effort_cost,
        punch_effort_free=args.punch_effort_free,
        hard_hit_pay=args.hard_hit_pay,
        landing_pay=args.landing_pay,
        force_rate_cost=args.force_rate_cost,
        punch_effort_others=args.punch_effort_others,
        guard_cost=args.guard_cost,
        unasked_punch_cost=args.unasked_punch_cost,
        proper_punch_pay=args.proper_punch_pay,
        target_pay=args.target_pay,
        target_tail=args.target_tail,
        target_hips=args.target_hips,
        target_help=args.target_help,
        hold_keys=args.hold_keys,
        groups=args.groups,
    )
    n, obs_size, act = engine.envs, engine.obs, engine.act
    # What the AI itself sees: all but the critics' own last numbers
    # (`--critic-inputs`), which the buffers and the critics keep.
    critic_only = engine.critic
    seen_size = obs_size - critic_only
    move_of = np.array([MOVES.index(clip) if clip in MOVES else 0 for clip in engine.all_clips])
    reference, reference_moves = engine.reference()
    judge = Judge(engine.amp, reference, reference_moves, device, window=args.judge_window)
    windows = Windows(n, args.judge_window)
    # Each fighter's style before a blow, paid through it; about the runs' mean at first.
    held_style = np.full(n, 0.25, np.float32)
    # Actions taken, and those held through a blow, for the summary.
    taken_all, held_all = 0, 0
    learner = xqc.Learner(
        1,
        obs_size,
        act,
        [gamma],
        1_000_000,
        device,
        args.critic_width,
        args.critic_depth,
        args.batch,
        lcp=args.lcp,
        actor_width=args.actor_width,
        bounded_scale=args.bounded_scale,
        critic_only=critic_only,
        lcp_free=lcp_free_inputs(args, seen_size, act),
        **aim_smoothing(args, seen_size, act),
    )
    # Its actions aim each joint across its whole range, where a move's own
    # AI's turned it at most 29 degrees past its recording: XQC's entropy
    # target (-|A|/2, a spread of about 0.15 before the tanh, 0.2 radians
    # on a knee) shook the copied AI off its feet 15 times a fighter-minute
    # as it began to practise (run one1), so the first runs tried four
    # times lower (`--entropy-per-action -2`, a spread of about 0.03). Held
    # so, the AI never tried a punch near the one its body can throw (run
    # counted), and the user's direction is not to restrict it: XQC's own
    # -0.5 is the default since 2026-12-08.
    learner.entropy_target = args.entropy_per_action * act
    # Its actions' learning rate, set before the first update records its
    # graph: XQC's 3e-4 by default (the first runs used a tenth of it).
    learner.set_rates(actor=args.actor_rate)
    # With `--anchor`, its actions kept near those it took (`xqc.Learner`'s
    # anchor; none by default, as in XQC).
    if args.anchor > 0:
        learner.anchoring = True
        learner.anchor.fill_(args.anchor)
    # The arms' aims kept near those they took more loosely, or more firmly
    # (`--arm-anchor`), than the rest of the body's: for the slope its
    # critics gave toward a faster punch, an anchor of 2 let run counted's
    # arms move at most 0.003 from their tries, where the punch the body can
    # throw is 1.4 away at the elbow.
    if args.arm_anchor is not None:
        learner.anchoring = learner.anchoring or args.arm_anchor > 0
        for aims in ARM_AIMS:
            learner.anchor[aims] = args.arm_anchor
    args.out.mkdir(parents=True, exist_ok=True)
    # The run's command as given, so that it can be run again exactly: the
    # notes named runs as "X's command with ...", which took a chain of
    # earlier runs to rebuild (2026-12-08).
    import shlex
    import sys

    (args.out / "command.txt").write_text(shlex.join(["python"] + sys.argv) + "\n", encoding="utf-8")
    text_log = open(args.out / "one_ai.txt", "w", encoding="utf-8")
    lines = []
    if args.init:
        run = Path(args.init[0])
        warm_start(learner, args.init, ["all"], obs_size, act, critic_only)
        if (run / "judge.pt").exists():
            judge.load(torch.load(run / "judge.pt", map_location=device, weights_only=False))
        # The rewards are scaled by the spread of the discounted return
        # (XQC's reward normalisation), which a run gone on from gathered
        # under its own discount: a longer one makes returns several times
        # larger, so the spread is measured afresh when the discount
        # differs (a run saved before the discount was kept with it: when
        # one is given).
        saved = learner.saved_gammas
        differs = abs(float(saved[0]) - gamma) > 1e-9 if saved is not None else bool(args.discount)
        if differs:
            learner.ret = [[1e-4, 0.0, 0.0] for _ in range(learner.moves)]
            learner.ret_max = [0.0] * learner.moves
            lines.append(f"Discount {gamma:g} a step; the return's spread measured afresh.")
        else:
            lines.append(f"Discount {gamma:g} a step, as the run gone on from had.")
        if args.fresh_buffer:
            # Its practice was gathered under other rewards, recordings or
            # clocks: the critics would learn from what no longer holds.
            learner.empty_buffers()
            lines.append(f"Went on from {run}: its AI, critics and judge, its buffer left behind.")
        else:
            lines.append(f"Went on from {run}: its AI, critics, buffer and judge.")
        freeze = args.actor_freeze if args.actor_freeze is not None else 0
        if args.fresh_critics:
            # New critics, the AI kept (`xqc.Learner.reset_critics`): the
            # ones carried on from run to run had worn, 16 to 36% of their
            # deeper layers' units dormant (`learner_health.py`).
            learner.reset_critics()
            lines.append("Its critics started afresh, the AI kept.")
        if args.teacher and args.copy_rounds > 0 and args.copy_samples > 0:
            # More copying of an AI already copied, the AI moving the
            # fighters from the first round, its jitter taught away if
            # asked (--copy-smooth).
            lines += copy_teachers(
                engine, learner, args.copy_samples, args.copy_rounds, args.copy_epochs, text_log, args.copy_smooth, student_first=True
            )
            copied_folder = args.out / "copied"
            (copied_folder / "ais").mkdir(parents=True, exist_ok=True)
            torch.save({"clips": ["all"], "learner": learner.state()}, copied_folder / "learner.pt")
            lines.append(export_policy.write_policy(learner.actor_states()[0], seen_size, act, copied_folder / "ais" / "free.bin"))
    else:
        if not args.teacher:
            raise SystemExit("--one-ai starts from the moves' own AIs (--teacher RUN\\ais) or an earlier one-AI run (--init RUN)")
        lines += copy_teachers(engine, learner, args.copy_samples, args.copy_rounds, args.copy_epochs, text_log, args.copy_smooth)
        # The AI as copied, before it practises on its own: kept, to set
        # beside what practice makes of it (`copied/ais/free.bin`).
        copied_folder = args.out / "copied"
        (copied_folder / "ais").mkdir(parents=True, exist_ok=True)
        torch.save({"clips": ["all"], "learner": learner.state()}, copied_folder / "learner.pt")
        lines.append(export_policy.write_policy(learner.actor_states()[0], seen_size, act, copied_folder / "ais" / "free.bin"))
        # The critics learn the new reward for about 20,000 samples before
        # the AI's actions follow them: one update a sample.
        freeze = args.actor_freeze if args.actor_freeze is not None else 20_000
    learner.actor_frozen_until = learner.updates + freeze
    # Following a move list (`--hide-moves-over`, with `--set ai_targets=true`):
    # its actor shown its move and the move's age (`one_ai::free_observation`:
    # the five moves' flags and the age, before the other's jaw and its own
    # last action) less and less once its actions are no longer held, until
    # it moves by its targets alone, as it plays; the critics see them all
    # along, and the smoothing reads them from the states as before.
    hiding = args.hide_moves_over > 0
    if hiding:
        if not any(setting.replace(" ", "") == "ai_targets=true" for setting in args.set):
            raise SystemExit("--hide-moves-over needs --set ai_targets=true: with nothing else to go by, the AI would not know its move")
        fight = seen_size - (act if args.last_action else 0)
        learner.actors.hide(range(fight - 9, fight - 3))
    copied = time.perf_counter()
    # Where XQC's learning-rate decay starts (`--lr-decay`): from full rates,
    # the run being the whole planned training, as each of these runs is;
    # with `--lr-decay-carry`, from where the run gone on from left it, one
    # decay over the runs together, as XQC's code makes over its one run.
    decay_from = learner.decay_done if args.lr_decay_carry else 0.0
    if args.lr_decay:
        set_decayed_rates(learner, args.actor_rate, decay_from)

    csv_file = open(args.out / "one_ai_log.csv", "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(
        ["round", "minutes", "samples", "samples_per_s", "task_reward", "style_reward", "judge_real", "judge_fake", "falls_a_minute", "knockouts_a_minute", "head_hits_a_minute", "flings_a_minute", "injuries_a_minute"]
    )
    obs, numbers = engine.reset()
    # Written a group at a time below.
    obs, numbers = obs.copy(), numbers.copy()
    practice_fields(engine)
    style_share = args.style_share
    samples, rounds, owed = 0, 0, 0.0
    saved_at = 0.0
    window = {"task": [], "style": []}
    started = time.perf_counter()
    mark = (started, 0)
    rows = []
    bold = BoldPunches(n, seen_size, act, args.last_action, args.bold_punches, args.seed) if args.bold_punches > 0 else None
    shake = ShakePrice(n, seen_size, act, args.last_action, args.shake_cost) if args.shake_cost > 0 else None
    # Each fighter's moment before, for the smoothing over three (Grad-CAPS).
    moments = Moments(n, obs_size) if learner.smooth_second else None
    # The pairs in groups (`--groups`): the engine steps one group while the
    # learner reads what another gave, chooses its next actions and queues
    # its updates, so neither waits for the other; with one group, every
    # pair at once, as before.
    groups = [slice(first, end) for first, end in engine.groups]
    action = np.zeros((n, act), np.float32)

    def hand_in(group: int, part: slice) -> None:
        """The AI's actions for the group's fighters, handed to the engine,
        and the updates they owe (--utd a sample) queued on the GPU, which
        runs them while the engine steps."""
        nonlocal owed
        timed_from = time.perf_counter()
        chosen = learner.act(obs[part], np.zeros(part.stop - part.start, np.int64))
        if bold is not None:
            chosen = bold.apply(obs[part], chosen, part)
        action[part] = chosen
        chose = time.perf_counter()
        spent["choosing"] += chose - timed_from
        engine.start(group, np.clip(chosen, -1, 1))
        if learner.ready():
            owed += args.utd * (part.stop - part.start)
            queued = int(owed)
            for _ in range(queued):
                learner.update()
            owed -= queued
        spent["queueing updates"] += time.perf_counter() - chose

    # How long the loop waited for the engine and for the GPU's updates, and
    # the GPU's own time on them, and what its own work went to, for the
    # summary.
    engine_waited, gpu_waited, gpu_time = 0.0, 0.0, 0.0
    spent = collections.Counter()
    practising = args.minutes > 0 or args.stop_samples > 0
    if practising:
        for group, part in enumerate(groups):
            hand_in(group, part)
    while practising:
        for group, part in enumerate(groups):
            waited = time.perf_counter()
            seen, after, task, ended, numbers_next = engine.wait(group)
            engine_waited += time.perf_counter() - waited
            count = part.stop - part.start
            # What each fighter did over the action, under the move it played,
            # scored by the judge, which learns from it too.
            played = move_of[numbers[part]]
            # A fighter that took no action (down or getting up, `--fight-on`)
            # gives nothing to learn from this step.
            acted = ended != 4
            # What a fighter did within a moment of a blow landing, by it or on
            # it, is not set before the judge (`ai_fighters::BLOW_HOLD`): no
            # recording shows a fist meeting a head, and the judges scored what a
            # landing does to the arm (the wrist bent by it) and the head as
            # unlike a person, so the AIs learned not to land. Such an action is
            # paid the style the fighter had before the blow, the judge learns
            # nothing from it, and its window starts afresh after it.
            # With --style-share 0 there is no judge: nothing is scored or learned.
            style = np.zeros(count, np.float32)
            taken_all += int(acted.sum())
            if style_share > 0:
                blown = engine.blows if engine.blows is not None else np.zeros(count, bool)
                judged_now = acted & ~blown
                seen_over = windows.add(engine.amp_seen, played, judged_now, part.start)
                if judged_now.any():
                    style[judged_now] = judge.reward(seen_over[judged_now], played[judged_now])
                    judge.remember(seen_over[judged_now], played[judged_now])
                held_now = acted & blown
                held_part = held_style[part]
                style[held_now] = held_part[held_now]
                held_part[judged_now] = style[judged_now]
                for i in np.nonzero(held_now)[0]:
                    windows.end(part.start + int(i))
                held_all += int(held_now.sum())
                judge.update()
            reward = (1.0 - style_share) * task + style_share * style
            if shake is not None:
                reward = reward - shake.price(obs[part], seen, acted, ended, part)
            fell = ended == 1
            reward[fell] = 0.0
            if bold is not None:
                bold.paid_for(reward, acted, part)
            # The GPU's updates waited for only now, so that it runs them
            # while the rewards above are worked out (any copy to the GPU
            # would wait for them too).
            waited = time.perf_counter()
            gpu_time += learner.wait()
            gpu_waited += time.perf_counter() - waited
            timed_from = time.perf_counter()
            who = np.nonzero(acted)[0]
            if len(who):
                mine = obs[part]
                before, known = (None, None) if moments is None else moments.before(part.start + who, mine[who], after[who])
                learner.store(
                    np.zeros(len(who), np.int64),
                    part.start + who,
                    mine[who],
                    action[part][who],
                    reward[who],
                    after[who],
                    fell[who].astype(np.float32),
                    before,
                    known,
                )
            spent["storing"] += time.perf_counter() - timed_from
            for i in np.nonzero((ended > 0) & acted)[0]:
                learner.forget_returns(part.start + int(i))
                windows.end(part.start + int(i))
            window["task"].append(float(task[acted].mean()) if acted.any() else 0.0)
            window["style"].append(float(style[acted].mean()) if acted.any() else 0.0)
            obs[part], numbers[part] = seen, numbers_next
            samples += count
            if hiding:
                shown = (learner.updates - learner.actor_frozen_until) / args.hide_moves_over
                learner.actors.hide_share.fill_(min(1.0, max(0.0, shown)))
            # The AI as it stands every --save-every minutes (`minute_K/ais`), to
            # check how far its results swing from one moment of training to the
            # next (`check_one_ai.ps1` on each).
            if args.save_every and time.perf_counter() - started >= saved_at + args.save_every * 60:
                timed_from = time.perf_counter()
                saved_at += args.save_every * 60
                snapshot = args.out / f"minute_{saved_at / 60:g}" / "ais"
                snapshot.mkdir(parents=True, exist_ok=True)
                (snapshot / "settings.txt").write_text("".join(f"{setting}\n" for setting in args.set), encoding="utf-8")
                (snapshot / "pay.txt").write_text(pay_lines(args), encoding="utf-8")
                export_policy.write_policy(learner.actor_states()[0], seen_size, act, snapshot / "free.bin")
                spent["saving the AI"] += time.perf_counter() - timed_from
            if samples // (64 * n) > rounds:
                rounds = samples // (64 * n)
                now = time.perf_counter()
                went = practice_fields(engine)
                spent["the log"] += time.perf_counter() - now
                row = [
                    rounds,
                    round((now - started) / 60, 2),
                    samples,
                    round((samples - mark[1]) / max(now - mark[0], 1e-9)),
                    round(float(np.mean(window["task"])), 4),
                    round(float(np.mean(window["style"])), 4),
                    round(judge.last["real"], 3),
                    round(judge.last["fake"], 3),
                    went["falls_a_minute"],
                    went["knockouts_a_minute"],
                    went["head_hits_a_minute"],
                    went["flings_a_minute"],
                    went["injuries_a_minute"],
                ]
                writer.writerow(row)
                csv_file.flush()
                rows.append(row)
                mark = (now, samples)
                # XQC's learning rates decaying linearly to a tenth over the
                # run (`--lr-decay`, the official config's `lr_end`), where
                # they had stayed at full: a run kept drifting late.
                if args.lr_decay:
                    elapsed = run_done(args, now - started, samples)
                    set_decayed_rates(learner, args.actor_rate, decay_from + (1.0 - decay_from) * elapsed)
                window = {"task": [], "style": []}
            # The group's next actions, unless the time is up: with one
            # group, in the order the loop took before groups (2026-12-06).
            if run_done(args, time.perf_counter() - started, samples) >= 1.0:
                practising = False
                break
            hand_in(group, part)
    training = time.perf_counter() - started
    engine.close()
    csv_file.close()

    state = learner.actor_states()[0]
    torch.save(
        {"algo": "xqc", "actors": {"all": state}, "obs": seen_size, "act": act, "one_ai": True, "minutes": training / 60, "settings": list(args.set)},
        args.out / "policy.pt",
    )
    torch.save({"clips": ["all"], "learner": learner.state()}, args.out / "learner.pt")
    torch.save(judge.state(), args.out / "judge.pt")
    folder = args.out / "ais"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.txt").write_text("".join(f"{setting}\n" for setting in args.set), encoding="utf-8")
    (folder / "pay.txt").write_text(pay_lines(args), encoding="utf-8")
    exported = export_policy.write_policy(state, seen_size, act, folder / "free.bin")

    def third(part: list) -> str:
        if not part:
            return "none"
        mean = lambda column: float(np.mean([float(row[column]) for row in part]))
        return (
            f"task reward {mean(4):.3f}, style reward {mean(5):.3f}, falls {mean(8):.2f}, joints hurt {mean(12):.2f}, legs flung out {mean(11):.2f}, "
            f"punches landing on a head {mean(10):.1f} a fighter-minute"
        )

    split = max(1, len(rows) // 3)
    lines += [
        f"Then practised in pairs by XQC for {training / 60:.1f} minutes: {samples:,} samples, {samples / max(training, 1e-9):.0f} a second "
        f"({taken_all:,} of them actions taken, {taken_all / max(training, 1e-9):.0f} a second; "
        f"{n} fighters, {args.threads} threads, {len(groups)} group{'s' if len(groups) > 1 else ''}), {learner.updates:,} updates, the AI's actions held for the first {freeze:,}; "
        f"reward {1 - style_share:g} the move's end and {style_share:g} the judge's style"
        + (f", each blow taken costing {args.blow_cost:g} by its speed over 9 m/s" if args.blow_cost else "")
        + (f", the muscles' switching on and off costing {args.force_rate_cost:g} by how far they switched" if args.force_rate_cost else "")
        + (f", the muscles' work costing {args.effort_cost:g} by how hard they worked" if args.effort_cost else "")
        + (f" (free for {args.punch_effort_free:g} s after a punch's key" + (", the other arm and the head still paying" if args.punch_effort_others else "") + ")" if args.punch_effort_free else "")
        + (f", a hand off its guard costing {args.guard_cost:g} a metre beyond 0.10 m" if args.guard_cost else "")
        + (f", a punch no key asked for costing {args.unasked_punch_cost:g} by how straight its arm stood" if args.unasked_punch_cost else "")
        + (f", a proper punch paid up to {args.proper_punch_pay:g} once by its speed, how soon and how level with the jaw, landed or not, and nothing for its fist coming nearer the jaw" if args.proper_punch_pay else "")
        + (f", each action paid up to {args.target_pay:g} for how near its fists, hips and chest were to its move list's targets, in place of the move's end" if args.target_pay else "")
        + (f" ({args.target_tail:g} of each place's pay falling off slowly, exp(-d / 0.25 m))" if args.target_tail else "")
        + (f" (the hips counting {args.target_hips:g} times their share)" if args.target_hips else "")
        + (f", the move list helping: the holds paid by it, and up to {args.target_help:g} an action for the hips near its own" if args.target_help else "")
        + (", the players pressing lean back, duck and block too" if args.hold_keys else "")
        + (f", its actor shown its move and the move's age less and less over the {args.hide_moves_over:,} updates after its first {freeze:,} (none after), its critics throughout" if args.hide_moves_over else "")
        + (f", a hard, early hit on the head paid up to {args.hard_hit_pay:g} more" if args.hard_hit_pay else "")
        + (f", each punch paid as it lands, up to {args.landing_pay:g} by how hard and how soon, and a quarter of that again as its fist comes back soon after, its coming to the jaw paid only while it goes out" if args.landing_pay else "")
        + (f"; the arms' aims kept near their tries at {args.arm_anchor:g}, the rest at {args.anchor:g}" if args.arm_anchor is not None else f"; its actions kept near their tries at {args.anchor:g}")
        + f", its learning rate {args.actor_rate:g}, its tries' entropy {args.entropy_per_action:g} an action"
        + ".",
    ]
    lines.append(
        f"The practice loop waited {engine_waited / 60:.1f} minutes for the engine and {gpu_waited / 60:.1f} for the GPU's updates "
        f"(the GPU's own time on them {gpu_time / 60:.1f}); its own work took the other {(training - engine_waited - gpu_waited) / 60:.1f}: "
        + ", ".join(f"{part} {seconds / 60:.2f}" for part, seconds in spent.most_common())
        + "."
    )
    if bold is not None:
        lines.append(bold.summary())
    if shake is not None:
        lines.append(shake.summary())
    if args.aim_smooth:
        lines.append(aim_smoothing_line(args, moments))
    if args.lcp:
        lines.append(
            f"The AI's played aims kept from changing faster than what it sees (LCP) at {args.lcp:g}"
            + (", its key, move and the other fighter left out." if args.lcp_free_keys else ", over everything it sees.")
        )
    lines.append(learner_line(args, gamma, learner.decay_done))
    lines += [
        f"First third: {third(rows[:split])}.",
        f"Last third: {third(rows[-split:])}.",
        f"Actions within a moment of a blow, kept from the judge and paid the style before it: {held_all:,} of {taken_all:,} ({100 * held_all / max(taken_all, 1):.1f}%).",
        f"From start to end {(time.perf_counter() - began) / 60:.1f} minutes (copying {(copied - began) / 60:.1f}).",
        "",
        exported,
    ]
    (args.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    text_log.close()
    print("\n".join(lines))
    # The check-up: what is wrong with the AI, what kind of problem each is,
    # and what to work on (`checkup.py`, RUN/checkup.txt).
    if not args.no_checkup:
        from checkup import run_checkup

        print("\nCheck-up (RUN/checkup.txt):")
        print(run_checkup(args.out))
