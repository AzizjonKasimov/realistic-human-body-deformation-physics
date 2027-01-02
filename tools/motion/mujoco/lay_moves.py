"""Teaches the one AI a movement its body can make but it has not found by trying,
in the practice fights themselves, keeping all else it does: a step found by
`step_search.py`, straight punches found by `punch_search.py`, the kicks that a learner
for them alone found by itself (`ppo.py --kick-school`), arms that rest in their guard, or
going back to its place unasked.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\lay_moves.py --init RUN\\policy.pt --out RUN2
        [--steps STEPS.json] [--punches PUNCHES.json] [--added ADDED.txt] [--kicker RUN3\\policy.pt] [--stepper RUN4\\policy.pt]
        [--walker RUN9\\policy.pt] [--guard RUN5\\policy.pt] [--blocker RUN6\\policy.pt] [--over RUN7\\policy.pt] [--drilled RUN8]
        [--pushed RUN10\\policy.pt]
        [--still-arms] [--returns]
        [--minutes 2]
        [--folder COPY]
        [--tired-arms 0.4] [--near-starts]

- `--steps` (2026-12-21, the user: "the AI would not want to step back almost never
  when I would press the button"): the AI's step back was no step but its weight
  shifted onto the rear foot, 15 cm and no farther, where the same body steps back at
  0.70 m/s by a script found in half a minute (the AI's own 0.21). Paid for getting to
  its place (`pair_env.PLACES`) it did not find the step by trying, in 5 million samples
  with small trials nor with trials twice as wide (runs step1, step2): moving both feet
  in turn is far from leaning, and every try between the two earns less.
- `--still-arms` (the same day): an arm that is not punching is held where the AI itself
  holds it on average, standing. Its arms tired two to three times as fast in the game as
  the hand-written fighters' of then, mostly by moving about while they had nothing to do
  (`pair_env.TIRING`), so that its punches landed ever softer; held still, they tire half
  as fast, and it lands its punches as before.

- `--punches` (the same day, the user: "the AI's were looking really hesitant or
  restricted to punch"): the fist sent straight at the other's jaw and back, the body
  behind it (`punch_search.Straight`), in place of an arm told to straighten and to bend
  by turns until it touched something.
- `--added` (the same day, the user: "Even with full power, the AIs cannot deliver good
  punches"): what the game itself showed that its punches lack, added to its own answers
  over a punch's first actions (`punch_search.py --added`; the engine's own search,
  `print_punch_ceiling`): the shoulder driven at the other, where the AI aimed it just ahead
  of where it was and its muscles braked it.
- `--kicker` (2027-01-01, the user: "just allow AI to find the good strikes by itself"): the
  strikes with its legs that a learner found which learned nothing else, paid for the
  damage they do (`ppo.py --kick-school`): whatever that answers while a kick is under way.
- `--stepper` (2027-01-01): the steps back of an AI that still takes them. Practised with kicks, which earn far more
  than its place does, the AI forgot its step back run by run, down to the same lean of 15 cm as before `--steps` taught
  it (32 cm in run best_fighter, 27 in both_b, 15 in arms_a), and practice at three times the pay for its place did not
  find it again (run step_a).
- `--walker` (2027-01-02, the user: "when I keeep coming towarsds the opponent then my character can start pushing the
  oponent with its weight"): how a learner that learned nothing else walks, in, out and into the other, while a step's key is
  held (`ppo.py --walk-school`).
- `--pushed` (the same day): how a learner that learned nothing else stays on his feet while the other walks into him
  (`ppo.py --pushed-school`). The one AI, which had never been walked into, lifted a leg and hopped.
- `--guard` (2027-01-01, the user: "yeah ok let's teach to defend itself"): how a learner that learned nothing else, each
  hit costing it what it pays the other, gets out of a kick's way (`ppo.py --guard-school`).
- `--blocker` (2027-01-01, the user: "I actually meant to have a button for blocking"): what a learner that learned nothing else
  does with its arms while it blocks (`ppo.py --block-school`).
- `--over` (the same day, the user: "it feels like there is an invisible wall that precvents it from going in", "it wpuld be
  nice if fighters can hit a fighter who is down"): how a learner that learned nothing else walks in on one who is down and strikes
  at him there (`ppo.py --fallen-school`).
- `--drilled` (2027-01-02, the same wish: kicks at one who lies flat did next to nothing, and no punch reached his head): what his own tries
  added to the kicks and the punch there, of which those were kept that did the most harm, and to his step back from there (`drill.py`).
- `--returns` (the same day, the user: "I would like to fix the pressing against each
  other"): a fighter whose place is well behind it steps back to it, and one that stands
  steps in to a place well ahead, as it does when a step's key is pressed, with no key.
  Its place is never nearer the other than `pair_env.CROWDING_ROOM`, but it had learned to
  go back to it only with the key: two fighters who got up, or began, chest to chest stood
  so for good (0.24 body heights apart after 20 s from 0.25), and each believed itself at
  its place. The steps are the AI's own, its legs' alone while it punches.

Shown the movement once, practice goes on from there (`ppo.py --init RUN2\\policy.pt`),
free to change it. Neither comes from a recording.

As `merge_riser.py` puts two AIs into one: in the pairs' practice, with places and
falls, the AI learns moment by moment to answer as it did with the script laid over
that; half the fights are played by the two together and half by the learner itself, so
that it also learns what to do where its own mistakes take it (DAgger: Ross, Gordon and
Bagnell 2011). `copy_teacher.py` does this for a fighter alone, which sees no other
fighter and never lies down, and would teach an AI that fights and gets up to forget both.

Writes `RUN2\\policy.pt`, with the critic it began with, and prints how near it came,
how fast it steps back and how fast its arms tire. `gaps.py` says more.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402
from drill import KINDS, Added as Drill  # noqa: E402
from punch_search import Added, Straight, standing_aims  # noqa: E402
from ppo import AGE_SEEN, CROSS_SEEN, JAB_SEEN, OBS, OUTS, TOLD, MASKED, Actor, Normaliser, Player, engine_action, is_down, load_actor, save  # noqa: E402
from step_search import BACK, LEGS  # noqa: E402

# An answer past this (before the tanh) is as good as it: an aim at the end of its
# range. The size of error that counts as one, as the fighter's trial noise is.
FARTHEST, ERROR = 2.5, 0.1


def practise_kicks() -> None:
    """Sets the practice about to be built as the AI's own was (its muscles, its places, getting up),
    with kicks."""
    fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = 0.02, (0.01, 0.03)
    fe.LANDING_PAY = 100.0
    pe.RISES, pe.START_DOWN, pe.PLACES = True, 0.0, True
    pe.KICKS, pe.PLAYERS, pe.PUNCH_STILL = True, pe.PLAYERS_KICKING, False


class Kicker:
    """The kicks of a learner that learned them alone (`ppo.py --kick-school`), laid over the answers of
    every fighter that kicks now, on its feet."""

    def __init__(self, path: Path, device):
        self.player = Player(torch.load(path, map_location="cpu", weights_only=False)).to(device)

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        kicks = (obs[:, fe.KICK:fe.KICK + 1] > 0.5) & ~is_down(obs)
        return torch.where(kicks, self.player(obs), answers)


class Guard:
    """How a learner that learned nothing else gets out of a kick's way (`ppo.py --guard-school`), laid over the answers of
    every fighter at whom one comes while he strikes nothing himself."""

    def __init__(self, path: Path, device):
        self.player = Player(torch.load(path, map_location="cpu", weights_only=False)).to(device)

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        return torch.where(copies.threatened()[:, None], self.player(obs), answers)


class Blocker:
    """How a learner that learned nothing else blocks (`ppo.py --block-school`), laid over the answers of every fighter who
    does."""

    def __init__(self, path: Path, device):
        self.player = Player(torch.load(path, map_location="cpu", weights_only=False)).to(device)

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        return torch.where(obs[:, fe.BLOCK:fe.BLOCK + 1] > 0.5, self.player(obs), answers)


class Over:
    """What a learner that learned nothing else does over one who is down (`ppo.py --fallen-school`), laid over the answers of
    every fighter on its feet then, but for one who blocks, which that learner never did, and, where another AI's steps back
    are taken (`--stepper`), for one who steps away from him: laid over those too, a learner that had only ever walked in on
    him took them back (run all_e, 2027-01-02)."""

    def __init__(self, path: Path, device, walks_alone: bool = False, stays: bool = False):
        self.player = Player(torch.load(path, map_location="cpu", weights_only=False)).to(device)
        # Whether only its way there is taken, the AI to teach striking as it does already.
        self.walks_alone, self.stays = walks_alone, stays

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        move = copies.move.reshape(-1)
        its = copies.over_him() & (move != fe.BLOCKING)
        if self.walks_alone:
            its = its & (move < fe.JAB)
        if self.stays:
            its = its & (move != fe.RETREAT)
        return torch.where(its[:, None], self.player(obs), answers)


class Drilled:
    """What a drill added to the kick, or the punch, at one who lies on the floor, or to the step back from him (`drill.Added`), laid over the
    answers of every fighter who does that there while the other's head is no higher than `LOW`, and in part up to `HIGH`."""

    LOW, HIGH = 0.20, 0.40

    def __init__(self, path: Path, n: int, device):
        self.added = Drill.read(path, device)
        self.off, self.low = torch.zeros(n, device=device), torch.zeros(n, device=device)
        self.going, self.since = torch.zeros(n, dtype=torch.bool, device=device), torch.zeros(n, device=device)

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        kind, move = self.added.kind, copies.move.reshape(-1)
        X, over_him = copies.t_xpos, copies.over_him()
        off = copies._to_his_middle(X).reshape(-1).float()
        if kind == "back":
            # (As long as he is told to step away, one step after another.)
            its = over_him & (move == fe.RETREAT)
            begins = its & ~self.going
            self.since = torch.where(begins, 0.0, self.since + 1.0)
            # (From farther off he steps back as ever.)
            nearer = ((0.75 - off) / 0.25).clamp(0.0, 1.0)
        else:
            kicks = kind.startswith("kick")
            age = (copies.k_age if kicks else copies.p_age).reshape(-1)
            its = over_him & ((move == fe.KICKING) if kicks else (move == fe.JAB) | (move == fe.CROSS))
            begins, self.since, nearer = its & (age < 1e-6), torch.round(age / pe.ACTION_SECONDS), 1.0
        self.going = its
        head = X[:, copies.upright[:, 1], 2].flip(1).reshape(-1).float() / copies.H
        self.off = torch.where(begins, off, self.off)
        if kind.startswith("kick"):
            # (Each from its own place: `pair_env.STRIKE_FROM`.)
            other = KINDS["kick" if kind == "kick_near" else "kick_near"]
            its = its & ((self.off - KINDS[kind]).abs() <= (self.off - other).abs())
        self.low = torch.where(begins, ((self.HIGH - head) / (self.HIGH - self.LOW)).clamp(0.0, 1.0) * nearer, self.low)
        with_it = self.added.over(answers, self.since, self.off, self.added.values * self.low[:, None, None, None])
        return torch.where(its[:, None], with_it, answers)


class Stepper:
    """The steps back of another AI (a `policy.pt`), laid over the answers of every fighter told to take one now, on
    its feet."""

    def __init__(self, path: Path, device):
        self.player = Player(torch.load(path, map_location="cpu", weights_only=False)).to(device)

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        back = (copies.move.reshape(-1) == fe.RETREAT) & ~is_down(obs)[:, 0]
        return torch.where(back[:, None], self.player(obs), answers)


class Walker(Stepper):
    """How a learner that learned nothing else walks (`ppo.py --walk-school`), laid over the answers of every fighter told to step
    now, in or out, on its feet and striking at nobody."""

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        move = copies.move.reshape(-1)
        walks = ((move == fe.ADVANCE) | (move == fe.RETREAT)) & ~is_down(obs)[:, 0]
        return torch.where(walks[:, None], self.player(obs), answers)


class Pushed(Stepper):
    """How a learner that learned nothing else is walked into (`ppo.py --pushed-school`), laid over the answers of every fighter who
    only stands there while the other walks into him."""

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        return torch.where(copies.pushed_now()[:, None], self.player(obs), answers)


class Steps:
    """The steps of `step_search.py`'s JSON, laid over every fighter's answers."""

    def __init__(self, path: Path, copies):
        found, ranges, dev = json.loads(path.read_text(encoding="utf-8")), copies.ranges, copies.dev
        self.walks = []
        for move, name in ((fe.ADVANCE, "in"), (fe.RETREAT, "out")):
            step = found.get(name)
            if step is None:
                continue
            columns = torch.zeros(OUTS, dtype=torch.bool, device=dev)
            aims = torch.zeros((2, OUTS), device=dev)
            for part, prefix in enumerate(("push_", "swing_")):
                for joint_name, joint in [(prefix + n, j) for n, j in LEGS.items()] + list(BACK.items()):
                    low, high = ranges[joint].tolist()
                    along = min(max(2.0 * (step[joint_name] - low) / (high - low) - 1.0, -0.985), 0.985)
                    aims[part, joint], columns[joint] = math.atanh(along), True
            self.walks.append((move, step["push_for"], step["step_for"], aims, columns))

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        """`answers` (before the tanh) with the script laid over those of the fighters taking one of
        its steps now."""
        move, age = copies.move.reshape(-1), (copies.age.reshape(-1) % pe.WALK_SECONDS).float()
        for which, push_for, step_for, aims, columns in self.walks:
            now = (move == which) & (age < step_for)
            aim = torch.where((age < push_for)[:, None], aims[0], aims[1])
            answers = torch.where(now[:, None] & columns, aim, answers)
        return answers


class StillArms:
    """Each arm that is not punching held where the AI holds it on average, standing (`aims`, before
    the tanh)."""

    def __init__(self, aims: torch.Tensor):
        self.aims, self.arms = aims, torch.tensor(fe.ARM_PLACES, device=aims.device)

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        punching, hand = copies.s["p_on"].bool().reshape(-1), copies.s["p_hand"].long().reshape(-1)
        up, answers = ~copies.floored.reshape(-1), answers.clone()
        for arm, joints in enumerate(self.arms):
            held = up & ~(punching & (hand == arm))
            answers[:, joints] = torch.where(held[:, None], self.aims[joints], answers[:, joints])
        return answers


class Returns:
    """A fighter whose place is well behind it steps back to it, and one that stands steps in to one
    well ahead, answering as `base` does told to step, with no key; while it punches, its legs alone,
    and back alone (stepping in as well cost its punches a twentieth of their speed)."""

    # How far off its place a return begins, and ends, in body heights; how long one lasts at most.
    FAR, NEAR = 0.08, pe.PLACE_NEAR

    def __init__(self, base, n: int, device):
        self.base, self.legs = base, torch.tensor(fe.LEG_PLACES, device=device)
        self.way, self.clock = torch.zeros(n, device=device), torch.zeros(n, device=device)

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        off, move, down = obs[:, fe.PLACE], copies.move.reshape(-1), copies.floored.reshape(-1)
        stepping = (move == fe.ADVANCE) | (move == fe.RETREAT)
        begins = (self.way == 0) & (off.abs() > self.FAR) & ~stepping & ~down
        self.way = torch.where(begins, torch.sign(off), self.way)
        self.clock = torch.where(begins, 0.0, self.clock + pe.ACTION_SECONDS)
        over = stepping | down | (self.way * off < self.NEAR) | (self.clock > pe.PLACE_WALK_SECONDS)
        self.way = torch.where(over, 0.0, self.way)
        told = obs.clone()
        told[:, JAB_SEEN - fe.JAB:CROSS_SEEN + 1] = 0.0
        told[:, JAB_SEEN - fe.JAB + fe.ADVANCE] = (self.way > 0).float()
        told[:, JAB_SEEN - fe.JAB + fe.RETREAT] = (self.way <= 0).float()
        told[:, AGE_SEEN] = self.clock.float() / fe.MOVE_AGE_MOST
        step, punching = self.base(told), move >= fe.JAB
        legs = answers.clone()
        legs[:, self.legs] = step[:, self.legs]
        answers = torch.where(((self.way != 0) & ~punching)[:, None], step, answers)
        return torch.where(((self.way < 0) & punching)[:, None], legs, answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True, help="the AI to teach (a policy.pt)")
    parser.add_argument("--steps", type=Path, help="step_search.py's JSON")
    parser.add_argument("--punches", type=Path, help="punch_search.py's JSON")
    parser.add_argument("--added", type=Path, help="what the engine's print_punch_ceiling found to add to its punches")
    parser.add_argument("--kicker", type=Path, help="the learner for the kicks alone (a policy.pt of ppo.py --kick-school)")
    parser.add_argument("--kickers", type=int, default=7, help="with --kicker: how many players of a try's draw kick (ppo.py --kickers)")
    parser.add_argument("--stepper", type=Path, help="an AI whose steps back the one taught is to take (a policy.pt)")
    parser.add_argument("--walker", type=Path, help="the learner for walking alone (a policy.pt of ppo.py --walk-school)")
    parser.add_argument("--pushed", type=Path, help="the learner for being walked into alone (a policy.pt of ppo.py --pushed-school)")
    parser.add_argument("--holders", type=int, default=0, help="how many players of a try's draw hold a step's key and walk on with it (ppo.py --holders)")
    parser.add_argument("--guard", type=Path, help="the learner for getting out of a kick's way alone (a policy.pt of ppo.py --guard-school)")
    parser.add_argument("--blocker", type=Path, help="the learner for the block alone (a policy.pt of ppo.py --block-school)")
    parser.add_argument("--blocks", action="store_true", help="the fighters block, as the AI to teach does already (--blocker has them block too)")
    parser.add_argument("--blockers", type=int, default=6, help="with either: how many players of a try's draw block (ppo.py --blockers)")
    parser.add_argument("--over", type=Path, help="the learner for blows at one who is down alone (a policy.pt of ppo.py --fallen-school)")
    parser.add_argument("--over-walks", type=Path, help="another such learner, whose way up to him is taken rather than --over's, and not its blows")
    parser.add_argument("--one-punch", action="store_true", help="as ppo.py --one-punch: the AI picks the arm of each punch itself")
    parser.add_argument("--drilled", type=Path, help="the folder of a drill, whose kick and punch at one who lies on the floor are taken (drill.py)")
    parser.add_argument("--leaves", type=float, default=0.3, help="with either: the share of tries in which a player walks away from one who is down (ppo.py --leaves)")
    parser.add_argument("--still-arms", action="store_true", help="hold each arm that is not punching still in its guard")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--returns", action="store_true", help="step back to its place, and in to it standing, with no key")
    parser.add_argument("--near-starts", action="store_true", help="as `ppo.py --near-starts`, tries that begin too near")
    parser.add_argument("--folder", type=Path, help="the copy to practise on (default: the AI's own)")
    parser.add_argument("--minutes", type=float, default=2.0)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--updates", type=int, default=16, help="learning updates an action of every fighter")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--memory", type=int, default=1_000_000)
    parser.add_argument("--start-down", type=float, default=0.35)
    parser.add_argument("--tired-arms", type=float, default=1.0, help="as `ppo.py --tired-arms`, how weak an arm may begin")
    parser.add_argument("--noise", type=float, default=0.05, help="noise the fights are played with, for variety")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.blocks = args.blocks or args.blocker is not None
    over = any(one is not None for one in (args.over, args.over_walks, args.drilled, args.walker, args.pushed))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "command.txt").write_text(shlex.join(["python"] + sys.argv) + "\n", encoding="utf-8")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    folder = args.folder or Path(saved["model_folder"])
    base = Player(saved).to(device)
    one = Actor(torch.zeros(OUTS).numpy()).to(device)
    load_actor(one, {k: v.to(device) for k, v in saved["actor"].items()})
    norm = Normaliser(OBS, [i for i in MASKED if i != TOLD[0]]).to(device)
    kept = norm.mask.clone()
    norm.load_state_dict(saved["norm"])
    norm.mask.copy_(kept)

    fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = 0.015, (0.004, 0.03)
    pe.PLAYERS = pe.PLAYERS_MASHING
    if args.kicker or args.guard or args.blocks or over:
        practise_kicks()
        # (Some lie limp for a while, as one knocked out does in the game: `pair_env.LIMP`.)
        pe.BLOCKS, pe.HIT_THE_FALLEN, pe.LIMP, pe.KNOCKS = args.blocks, over, 4.0 if over else 0.0, 0.3 if over else 0.0
        pe.START_HALFWAY = 0.25 if over else pe.START_HALFWAY
        pe.PLAYERS = pe.players_kicking(args.kickers, args.blockers if args.blocks else 0, args.holders)
        pe.ONE_PUNCH = args.one_punch
        pe.LEAVES, pe.FALLEN_NEAR = args.leaves if over else 0.0, (0.05, 0.65)
    pe.RISES, pe.START_DOWN, pe.PLACES, pe.TIRED_ARMS = True, args.start_down, True, args.tired_arms
    if args.near_starts:
        pe.START_SPACINGS = pe.NEAR_SPACINGS
    from pair_gpu import PairGpu

    copies = PairGpu(folder, args.worlds, args.seed, vary=True, pay="hard")
    with torch.no_grad():
        guard = standing_aims(copies, base)
    scripts = [Steps(args.steps, copies)] if args.steps else []
    if args.returns:
        scripts.append(Returns(base, 2 * args.worlds, device))
    if args.still_arms:
        scripts.append(StillArms(guard))
    if args.punches:
        scripts.append(Straight.read(args.punches, guard))
    if args.added:
        scripts.append(Added.read(args.added, device))
    if args.stepper:
        scripts.append(Stepper(args.stepper, device))
    if args.walker:
        scripts.append(Walker(args.walker, device))
    if args.pushed:
        scripts.append(Pushed(args.pushed, device))
    if args.kicker:
        scripts.append(Kicker(args.kicker, device))
    if args.guard:
        scripts.append(Guard(args.guard, device))
    if args.blocker:
        scripts.append(Blocker(args.blocker, device))
    if args.over:
        scripts.append(Over(args.over, device, stays=args.stepper is not None))
    if args.over_walks:
        scripts.append(Over(args.over_walks, device, walks_alone=True))

    if args.drilled:
        scripts += [Drilled(path, 2 * args.worlds, device) for path in sorted(args.drilled.glob("drilled_*.pt"))]

    def scripted(obs):
        answers = base(obs)
        for script in scripts:
            answers = script.over(obs, answers, copies)
        return answers

    n = 2 * args.worlds
    seen, answered = torch.zeros((args.memory, OBS), device=device), torch.zeros((args.memory, OUTS), device=device)
    kind = torch.zeros(args.memory, dtype=torch.long, device=device)
    filled, at = 0, 0
    learned = [p for name, p in one.named_parameters() if name != "log_std"]
    opt = torch.optim.Adam(learned, lr=3e-4, eps=1e-8)
    obs = copies.reset()
    # What the AI never saw measured first (its place is new to one that learned without).
    before = fe.seen_now(saved["actor"]["body.0.weight"].shape[1])
    newly_seen = [i for i in range(OBS) if i not in before]
    if not saved.get("places"):
        newly_seen = sorted(set(newly_seen) | {fe.PLACE})
    first = [obs]
    for _ in range(60):
        with torch.no_grad():
            obs = copies.step(engine_action(torch.tanh(scripted(obs))))[0]
        first.append(obs)
    first = torch.cat(first)
    with torch.no_grad():
        if newly_seen:
            norm.mean[newly_seen], norm.var[newly_seen] = first[:, newly_seen].mean(0), first[:, newly_seen].var(0)
            # (Whether it is asked for a kick, or a block, is 0 or 1 as the other moves are, however rare it was.)
            told = [at for at in (fe.KICK, fe.BLOCK) if at in newly_seen]
            norm.mean[told], norm.var[told] = 0.0, 0.1
            one.body[0].weight[:, newly_seen] = 0.0
    # The first half of the worlds' fighters moved by the AI and the script, the rest by the learner.
    by_both = (torch.arange(n, device=device) < n // 2)[:, None]
    began, said = time.perf_counter(), 0.5
    falls, minutes_up = torch.zeros(2, device=device), torch.zeros(2, device=device)
    back, backs, tired = (torch.zeros(2, device=device) for _ in range(3))
    thrown, landed, turned = (torch.zeros(2, device=device) for _ in range(3))
    kicked, kicks_landed, kicks_fell = (torch.zeros(2, device=device) for _ in range(3))
    speed_at, tiring_at, punched_at, landed_at, turn_at, kicked_at, kick_landed_at, kick_fell_at = (
        list(pe.INFO_NAMES).index(name) for name in ("speed", "tiring", "punched", "landed", "head_turn", "kicked", "kick_landed",
                                                     "kick_fell"))
    while (gone := (time.perf_counter() - began) / 60.0) < args.minutes:
        with torch.no_grad():
            theirs = scripted(obs).clamp(-FARTHEST, FARTHEST)
            mine = one(norm(obs))
            where = (torch.arange(n, device=device) + at) % args.memory
            down = is_down(obs)[:, 0]
            seen[where], answered[where] = obs, theirs
            stepping = (copies.move == fe.ADVANCE) | (copies.move == fe.RETREAT)
            punching = copies.s["p_on"].bool().reshape(-1)
            kicking = copies.s["k_on"].bool().reshape(-1)
            kind[where] = torch.where(down, 2, torch.where(kicking, 4, torch.where(punching, 3, stepping.reshape(-1).long())))
            # (Its steps back apart, where they are what is taught.)
            kind[where] = torch.where((copies.move.reshape(-1) == fe.RETREAT) & ~down & bool(args.stepper or args.walker), 5, kind[where])
            kind[where] = torch.where(copies.threatened() & bool(args.guard), 6, kind[where])
            kind[where] = torch.where(copies.pushed_now() & bool(args.pushed), 10, kind[where])
            kind[where] = torch.where(copies.move.reshape(-1) == fe.BLOCKING, 7, kind[where])
            kind[where] = torch.where(copies.over_him() & over, 8, kind[where])
            kind[where] = torch.where(copies.over_him() & over & (copies.move.reshape(-1) >= fe.JAB) & (copies.move.reshape(-1) != fe.BLOCKING), 9, kind[where])
            at, filled = (at + n) % args.memory, min(filled + n, args.memory)
            u = torch.where(by_both, theirs, mine) + args.noise * torch.randn_like(mine)
            retreating = (copies.move.reshape(-1) == fe.RETREAT) & ~down
            obs, _pay, fell, _out, _final, info = copies.step(engine_action(torch.tanh(u)))
            for k, who in enumerate((by_both[:, 0], ~by_both[:, 0])):
                falls[k] += (fell & who).sum()
                minutes_up[k] += (~down & who).sum() / 1800.0
                tired[k] += info[~down & who, tiring_at].sum() / 30.0
                back[k] += info[retreating & who, speed_at].sum()
                backs[k] += (retreating & who).sum()
                thrown[k] += info[who, punched_at].sum()
                landed[k] += info[who, landed_at].sum()
                turned[k] += info[who, turn_at].sum()
                kicked[k] += info[who, kicked_at].sum()
                kicks_landed[k] += info[who, kick_landed_at].sum()
                kicks_fell[k] += info[who, kick_fell_at].sum()
        for group in opt.param_groups:
            group["lr"] = 3e-4 * (0.5 + 0.5 * math.cos(math.pi * gone / args.minutes)) + 1e-5
        for _ in range(args.updates):
            idx = (torch.rand(args.batch, device=device) * filled).long()
            off = (((one(norm(seen[idx])) - answered[idx]) / ERROR) ** 2).mean(1)
            # Each kind of moment (on its feet, in a step, down, punching, kicking, stepping back, a kick coming, blocking, over one
            # who is down, striking at him there, and being walked into) weighs alike.
            loss = sum((off * (kind[idx] == k)).sum() / (kind[idx] == k).sum().clamp(min=1) for k in range(11))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(learned, 1.0)
            opt.step()
        if gone >= said:
            said += 0.5
            with torch.no_grad():
                idx = (torch.rand(100_000, device=device) * filled).long()
                off = (one(norm(seen[idx])) - answered[idx]).abs().mean(1)
                shares = [float(off[kind[idx] == k].mean()) for k in range(11)]
            f, m, b = falls.cpu().numpy(), minutes_up.cpu().numpy(), (back / backs.clamp(min=1)).cpu().numpy()
            w, hits = tired.cpu().numpy(), torch.stack([100 * landed / thrown.clamp(min=1), turned / landed.clamp(min=1)]).cpu().numpy()
            legs = torch.stack([kicked / minutes_up.clamp(min=1e-9), 100 * kicks_landed / kicked.clamp(min=1),
                                100 * kicks_fell / kicked.clamp(min=1)]).cpu().numpy()
            for tally in (falls, minutes_up, back, backs, tired, thrown, landed, turned, kicked, kicks_landed, kicks_fell):
                tally.zero_()
            print(f"{gone:4.1f} min, {filled:,} moments kept: off by {shares[0]:.3f} on its feet, {shares[1]:.3f} in a step, "
                  f"{shares[2]:.3f} down, {shares[3]:.3f} punching, {shares[4]:.3f} kicking, {shares[5]:.3f} stepping back, {shares[6]:.3f} a kick coming, {shares[7]:.3f} blocking, {shares[8]:.3f} over one who is down, {shares[9]:.3f} striking at him, {shares[10]:.3f} walked into "
                  "(before the tanh); " + "; ".join(
                      f"{name} {f[k] / max(m[k], 1e-9):.2f} falls a fighter-minute, the hips stepping back at {b[k]:+.2f} m/s, "
                      f"the arms tiring {w[k] / max(m[k], 1e-9):.1f} a minute, {hits[0, k]:.0f}% of punches landed at {hits[1, k]:.1f} rad/s"
                      + (f", {legs[0, k]:.1f} kicks a minute, {legs[1, k]:.0f}% landed, a fall in {legs[2, k]:.0f}%" if args.kicker or args.guard else "")
                      for k, name in ((1, "by itself"), (0, "the AI and the script"))), flush=True)
    path = args.out / "policy.pt"
    save(path, one, norm, folder, 0, args.minutes, None, saved.get("down_log_std", torch.full((OUTS,), math.log(0.15))))
    if "critic" in saved:
        # The value it had, for `ppo.py --keep-critic` to go on from (with --actor-freeze: the pay is
        # another), widened as it is loaded.
        from ppo import Critic

        critic = Critic(told=True)
        critic.load(saved)
        made = torch.load(path, map_location="cpu", weights_only=False)
        torch.save({**made, "critic": critic.state_dict()}, path)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
