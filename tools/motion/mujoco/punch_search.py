"""Straight punches for the AI to learn: the fist sent along the line from where it is to
the other fighter's jaw, the elbow opened all the way, the hand brought straight back; and
the search for how the legs and the trunk drive them to do the most damage, in the practice
fights themselves, thousands of punches a candidate, on the GPU.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\punch_search.py --init RUN\\policy.pt --out PUNCHES.json
        [--generations 12] [--seconds 5] [--tired-arms 0.4]
    ... punch_search.py --init RUN\\policy.pt --show PUNCHES.json     # what they do, beside the AI's own

Made on 2026-12-21, the user having played the AI back3: "the AI's were looking really
hesitant or restricted to punch. I think we should not reward AIs for punch speed because
I think they find some loophole". They had: a tenth of a second into its punch the AI told
its arm to straighten and to bend by turns, 15 times a second (`print_ai_punch_trace`: the
elbow aimed at -129, 17, -128, 14, -103, 16 degrees), so that the fist hung half way out,
the forearm upright, and shook by the other's head for 0.4 s until it touched it fast enough
to count; the punching arm's jumps cost nothing in practice, a landing paid more the sooner
it came, and its hips went 6 to 9 cm back meanwhile. Searches that added to those answers
gained 6 to 9% (the version of this tool before).

Here the arm is not the AI's: `Straight` moves it by where the shoulder, the elbow and the
fist are and where the jaw is, all of which the AI sees, so that it can learn to do so from
any distance: the elbow opens as fast as it can and the shoulder turns just so much that the
fist keeps to its line (the triangle from the shoulder over the elbow to where the line will
be reached next); once the fist is through the face, or the arm is straight (`ARM_OUT`) and
the trunk's turn over (`OUT_LEAST`), or `out_for` after the key, the arm goes back to its
guard. The trunk turns behind it as the engine showed it must (`TURN`). How closely the
shoulder follows, when the arm sets off, how long it goes out, how high it aims and what the
back and the legs add to the AI's own answers over the first two tenths of a second
(`PHASES`) are searched for by the cross-entropy method, the jab and the cross side by side:
a punch is worth the square of how hard it turned the head, whenever it landed and however
fast, and a fall of its fighter within the second costs `FALL`.

Writes the numbers as JSON, for `lay_moves.py --punches` to teach the AI.

With `--added` it searches instead for what to add to the AI's own answers over a punch's first
actions, for its arm, its trunk's turn and its back (`Added`; `--out` is then a text file, for
`lay_moves.py --added`). Made the same day, the user: "Even with full power, the AIs cannot deliver
good punches". In the game, a search of the same numbers (`print_punch_ceiling`) had the same body
turn the head of a fighter standing still by 32.6 rad/s with a cross and 27.1 with a jab where the
AI's own did 21.7 and 18.0: its shoulder drove at the other first, where `Straight`'s keeps the fist
on its line and so is braked by its own muscles. The game is slow to search and this copy quick, but
its arm is quicker too: `--slow-muscles` has them switch on as late as makes up for it. What it finds
is to be tried in the game (`print_punch_ceiling` with `RP_ROUNDS=0 RP_FROM=FILE`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402

# A punch's numbers: its arm's, each about 0 and 1 wide (`Straight.arm`), then what is added
# to the back's and the legs' answers (before the tanh) in each part of a punch by its age in
# seconds.
ARM = ("follow", "opening", "calm", "set_off", "out_for", "up")
# The trunk's two outputs (each -1 to 1, the last one held) over a punch's first actions, until its
# arm turns back: the pelvis's, 1 the lead hip forward, and the chest's, -1 the lead shoulder forward
# and 1 the rear one. The jab winds its shoulder up a little and brings it through with the lead hip;
# the cross brings the rear shoulder through with the hips turning to square. Read from the engine
# (`print_punch_timing`, 2026-12-21), not searched for here: the engine's arm takes 15 to 20 ms longer
# to get there than the copy's, and with the turn begun with the arm, as the AI's was, the shoulder had
# stopped by the time the fist landed. Begun an action later, the same fists at the same speed land
# with 1.8 and 2.0 kg behind them, not 0.7 and 1.2, and turn the head 18 and 23 rad/s, not 10 and 19.
# (The pelvis turned the other way in the jab hit as hard, its thighs crossing.)
TURN = (((0.0, 1.0), (0.5, -0.5, -1.0)), ((0.0, -0.4), (0.0, 1.0)))
PHASES = ((0.0, 0.10), (0.10, 0.20))
BODY = fe.TRUNK_PLACES + fe.LEG_PLACES
SIZE = len(ARM) + len(PHASES) * len(BODY)
# An answer this far out (before the tanh) aims a joint at the end of its range.
FARTHEST = 2.5
# How straight an arm is out (its share of its length), and how long after its key it stays out at
# least, in seconds: until the trunk's turn has brought its shoulder all the way.
ARM_OUT, OUT_LEAST = 0.96, 0.15
# How near the jaw's joint, in body heights, a fist is through the face it hit (7 cm: the skin is
# 12 to 15 cm off it).
THROUGH = 0.04
# What a fall costs against a landing's pay, 100 at a knockout's turning, and what each unit
# of a number's square costs, so that what does nothing stays as it was.
FALL, WEIGHT = 30.0, 0.005
# The same for what `Added` adds, each number a share of a joint's whole way.
ADDED_WEIGHT = 0.1
KEPT = 0.2
# Where the search begins, in radians from the stance: the rear leg straightening behind the punch
# and the back leaning into it, about as `teacher_search.py` found them for one fighter at a
# partner standing still (2026-12-17).
DRIVE = {13: 0.40, 14: 0.40, 15: 0.15, 0: 0.05, 1: 0.10}


# A punch's first actions that `Added` adds to, and what it adds to: the punching arm's three joints,
# the pelvis's turn and the chest's, the lower back and the middle back, as shares of the way from
# the middle to the end of their ranges.
ADDED_ACTIONS = 5
ADDED_PLACES = [list(arm) + [fe.JOINTS, fe.JOINTS + 1] + list(fe.TRUNK_PLACES) for arm in fe.ARM_PLACES]
ADDED = ADDED_ACTIONS * len(ADDED_PLACES[0])


class Added:
    """What to add to the AI's own answers over a punch's first actions. `numbers`: ((fighters or 1,
    2 hands, `ADDED`)), an action after another. Its file is the engine's too (`print_punch_ceiling`):
    a line a punch, its name and its numbers."""

    def __init__(self, numbers: torch.Tensor):
        self.numbers, self.places = numbers, torch.tensor(ADDED_PLACES, device=numbers.device)

    @classmethod
    def read(cls, path: Path, device) -> "Added":
        lines = dict(line.split(maxsplit=1) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        return cls(torch.tensor([[[float(value) for value in lines[name].split()] for name in ("jab", "cross")]], device=device))

    @staticmethod
    def write(path: Path, middle: np.ndarray) -> None:
        path.write_text("".join(f"{name} {' '.join(f'{value:.3f}' for value in row)}\n" for name, row in zip(("jab", "cross"), middle)),
                        encoding="utf-8")

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        n = len(answers)
        rows = torch.arange(n, device=answers.device)
        punching, hand = copies.s["p_on"].bool().reshape(-1), copies.s["p_hand"].long().reshape(-1)
        action = (copies.p_age.reshape(-1) / pe.ACTION_SECONDS).round().long()
        more = self.numbers.expand(n, -1, -1)[rows, hand].reshape(n, ADDED_ACTIONS, -1)[rows, action.clamp(0, ADDED_ACTIONS - 1)]
        places = self.places[hand]
        told = torch.atanh((torch.tanh(answers.gather(1, places)) + more).clamp(-0.985, 0.985))
        now = (punching & (action < ADDED_ACTIONS))[:, None]
        return answers.scatter(1, places, torch.where(now, told, answers.gather(1, places)))


class Straight:
    """Each fighter's punching arm sent straight at the other's jaw and back, and its body behind
    it, laid over the AI's answers. `numbers` ((fighters or 1, 2 hands, SIZE)); `guard` (the
    outputs' values, before the tanh) is where the arm goes back to."""

    def __init__(self, numbers: torch.Tensor, guard: torch.Tensor):
        self.numbers, self.guard = numbers, guard
        self.body = torch.tensor(BODY, device=numbers.device)
        self.back = None

    @classmethod
    def read(cls, path: Path, guard: torch.Tensor) -> "Straight":
        found = json.loads(path.read_text(encoding="utf-8"))
        return cls(torch.tensor([[found["jab"], found["cross"]]], dtype=torch.float32, device=guard.device), guard)

    @staticmethod
    def arm(x: torch.Tensor) -> tuple:
        """What the arm's numbers stand for: how many times what the shoulder must turn its aim
        goes ahead of it (its muscles are a spring and a damper), how fast the elbow is taken to open
        as it sets off (rad/s), how much of the turning it has already the aim takes off (s: an arm
        on its way swings on past its aim), when the arm sets off and when it turns back (s after the key), and
        how far over the jaw's joint it aims (body heights): there, about 7 cm under the middle of
        the head, a blow turns the head far harder than 5 to 11 cm higher, where the AI's own
        punches landed."""
        return (2.5 * torch.exp(0.3 * x[..., 0]), 15.0 * torch.exp(0.3 * x[..., 1]), (0.02 + 0.01 * x[..., 2]).clamp(min=0.0),
                (0.03 * x[..., 3]).clamp(0.0, 0.07), (0.36 + 0.05 * x[..., 4]).clamp(0.20, 0.50), 0.012 * x[..., 5])

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        s, X, W, H = copies.s, copies.t_xpos, copies.W, copies.H
        n = 2 * W
        world, side = torch.arange(n, device=copies.dev) // 2, torch.arange(n, device=copies.dev) % 2
        punching, hand = s["p_on"].bool().reshape(-1), s["p_hand"].long().reshape(-1)
        age = copies.p_age.reshape(-1)
        x = self.numbers.expand(n, -1, -1)[torch.arange(n, device=copies.dev), hand]
        follow, opening, calm, set_off, out_for, up = self.arm(x)
        facing = copies.facing[side]

        def own(sites):
            at = X[world, sites]
            return torch.stack([at[:, 0] * facing, at[:, 2]], dim=-1) / H

        a, b = copies.arm_a[side, hand], copies.arm_b[side, hand]
        shoulder, elbow, wrist, fist = own(a[:, 0]), own(a[:, 1]), own(a[:, 2]), own(b[:, 2])
        jaw = own(copies.jaw_site[1 - side])
        jaw = torch.stack([jaw[:, 0], jaw[:, 1] + up], dim=-1)
        # Along the line to the jaw, or, there already, on along the arm's own.
        way = torch.where((jaw[:, 0] - fist[:, 0] > 0.05)[:, None], jaw - fist, jaw - shoulder)
        way = way / way.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        joints = copies.arm_j[hand]
        turns = obs[:, fe.TURNS:fe.TURNS + fe.JOINTS].gather(1, joints)
        speeds = obs[:, fe.TURN_SPEEDS:fe.TURN_SPEEDS + fe.JOINTS].gather(1, joints) / 0.1
        # How far the elbow will be bent an action from now, opening as fast as it does or, setting
        # off, `opening`; and where the upper arm must then point for the fist to be on its line: the
        # triangle from the shoulder over the elbow to the line.
        arm, lower = elbow - shoulder, fist - elbow
        now = torch.atan2(arm[:, 1], arm[:, 0])
        bend = torch.atan2(arm[:, 0] * lower[:, 1] - arm[:, 1] * lower[:, 0], (arm * lower).sum(-1))
        bend = (bend - torch.maximum(-speeds[:, 1], opening) * pe.ACTION_SECONDS).clamp(min=0.05)
        arm, lower = arm.norm(dim=-1), lower.norm(dim=-1)
        ahead, aside = arm + lower * torch.cos(bend), lower * torch.sin(bend)
        from_it = fist - shoulder
        middle = (from_it * way).sum(-1)
        along = -middle + (middle**2 - (from_it**2).sum(-1) + ahead**2 + aside**2).clamp(min=0.0).sqrt()
        to = from_it + way * along.clamp(min=0.0)[:, None]
        rises = torch.atan2(to[:, 1], to[:, 0]) - torch.atan2(aside, ahead) - now
        rises = torch.atan2(torch.sin(rises), torch.cos(rises))
        fore, held = wrist - elbow, fist - wrist
        off = torch.atan2(fore[:, 1], fore[:, 0]) - torch.atan2(held[:, 1], held[:, 0])
        off = torch.atan2(torch.sin(off), torch.cos(off))
        aims = torch.stack([turns[:, 0] + follow * rises - calm * speeds[:, 0], torch.full_like(rises, -10.0), turns[:, 2] + 2.0 * off], dim=-1)
        low, high = copies.ranges[joints][..., 0], copies.ranges[joints][..., 1]
        out = torch.atanh((2.0 * (aims - low) / (high - low) - 1.0).clamp(-0.985, 0.985))
        # Back once the fist is through the face or the arm is out: a tired arm takes longer to get
        # there. (By what the AI sees: taught to turn back as its punch landed, which it cannot see,
        # it turned back about when they do, a cross that met nothing before its arm was out.)
        out_now = ((fist - shoulder).norm(dim=-1) * H / copies.arm_length[hand] > ARM_OUT) & (age >= OUT_LEAST - 1e-6)
        through = (jaw - fist).norm(dim=-1) < THROUGH
        if self.back is None:
            self.back = torch.zeros(n, dtype=torch.bool, device=copies.dev)
        self.back = punching & (age > 1e-6) & (self.back | through | out_now | (age >= out_for - 1e-6))
        going = (age >= set_off - 1e-6) & ~self.back
        arm = torch.where(going[:, None], out, self.guard[joints])
        answers = answers.clone()
        rows = torch.arange(n, device=copies.dev)[:, None]
        answers[rows, joints] = torch.where(punching[:, None], arm, answers[rows, joints])
        action = (age / pe.ACTION_SECONDS).round().long()
        for which, turns_by in enumerate(TURN):
            now = punching & (hand == which) & ~self.back
            for part, turn in enumerate(turns_by):
                aim = torch.atanh(torch.tensor(turn, device=copies.dev).clamp(-0.985, 0.985))[action.clamp(max=len(turn) - 1)]
                answers[:, fe.JOINTS + part] = torch.where(now, aim, answers[:, fe.JOINTS + part])
        for part, (first, last) in enumerate(PHASES):
            now = punching & (age >= first - 1e-6) & (age < last - 1e-6)
            added = x[:, len(ARM) + part * len(BODY):len(ARM) + (part + 1) * len(BODY)]
            answers[:, self.body] += torch.where(now[:, None], added, 0.0)
        return answers


def standing_aims(copies, answer, actions: int = 60) -> torch.Tensor:
    """The AI's own answers on average over the moments it had stood for half a second: its guard."""
    from ppo import engine_action

    obs, kept = copies.reset(), []
    for _ in range(actions):
        answers = answer(obs)
        kept.append(answers[((copies.move == fe.STAND) & (copies.age > 0.5) & ~copies.floored).reshape(-1)])
        obs = copies.step(engine_action(torch.tanh(answers)))[0]
    return torch.cat(kept).mean(0)


def own_answers(copies, answer, actions: int = 90) -> np.ndarray:
    """What the AI itself answers for its body on average in each part of its punches: (hand, part,
    `BODY`'s place)."""
    from ppo import engine_action

    obs = copies.obs.reshape(copies.n, fe.OBS).clone()
    total, count = torch.zeros((2, len(PHASES), len(BODY)), device=copies.dev), torch.zeros((2, len(PHASES)), device=copies.dev)
    body = torch.tensor(BODY, device=copies.dev)
    for _ in range(actions):
        answers = answer(obs)
        punching, hand = copies.s["p_on"].bool().reshape(-1), copies.s["p_hand"].long().reshape(-1)
        age = copies.p_age.reshape(-1)
        for which in (0, 1):
            for part, (first, last) in enumerate(PHASES):
                now = punching & (hand == which) & (age >= first - 1e-6) & (age < last - 1e-6)
                total[which, part] += answers[now][:, body].sum(0)
                count[which, part] += now.sum()
        obs = copies.step(engine_action(torch.tanh(answers)))[0]
    return (total / count.clamp(min=1.0)[..., None]).cpu().numpy()


def play(copies, answer, script, steps: int) -> dict:
    """`steps` actions of every fighter with `script` laid over its answers (None: its own): for
    each fighter and hand its punches thrown, their pay, landings, landing speeds, weights and head
    turns, how straight the arm got, summed, and its falls soon after."""
    from ppo import engine_action

    names = list(pe.INFO_NAMES)
    at = {name: names.index(name) for name in ("punched", "landed", "landing_speed", "landing_weight", "head_turn")}
    n = copies.n
    sums = {name: torch.zeros((n, 2), device=copies.dev)
            for name in ("thrown", "pay", "landed", "speed", "weight", "turn", "hard", "falls", "straight", "hips", "over")}
    last = torch.zeros(n, dtype=torch.long, device=copies.dev)
    since = torch.full((n,), 99, dtype=torch.long, device=copies.dev)
    furthest, began = torch.zeros(n, device=copies.dev), torch.zeros(n, device=copies.dev)
    rows = torch.arange(n, device=copies.dev)
    obs = copies.obs.reshape(n, fe.OBS).clone()
    for _ in range(steps):
        answers = answer(obs)
        if script is not None:
            answers = script.over(obs, answers, copies)
        obs, _pay, fell, _out, _final, info = copies.step(engine_action(torch.tanh(answers)))
        X = copies.t_xpos
        hips = copies._own_x(X, copies.pelvis_b).reshape(-1)
        arms = ((X[:, copies.knuckles] - X[:, copies.shoulders]).norm(dim=-1) / copies.arm_length).reshape(n, 2)
        # (A landing is told of its own punch: the hand as it was.)
        landed, turn = info[:, at["landed"]], info[:, at["head_turn"]]
        jaw_z, fist_z = copies._jaws(X)[1].reshape(-1), X[:, copies.knuckles, 2].reshape(n, 2) / copies.H
        for name, value in (("landed", landed), ("speed", landed * info[:, at["landing_speed"]]), ("weight", landed * info[:, at["landing_weight"]]),
                            ("turn", landed * turn), ("hard", landed * (turn >= pe.KNOCKOUT_TURN / 2)),
                            ("pay", landed * 100.0 * (turn / pe.KNOCKOUT_TURN).clamp(max=1.0) ** 2), ("falls", (fell & (since < 30)).float()),
                            ("hips", landed * (hips - began) * fe.METRES * 100), ("over", landed * (fist_z[rows, last] - jaw_z) * fe.METRES * 100)):
            sums[name][rows, last] += value
        punched = info[:, at["punched"]] > 0
        sums["straight"][rows, last] += torch.where(punched, furthest, 0.0)
        furthest = torch.where(punched, 0.0, torch.maximum(furthest, arms[rows, last]))
        last = torch.where(punched, copies.s["p_hand"].long().reshape(-1), last)
        since, began = torch.where(punched, 0, since + 1), torch.where(punched, hips, began)
        sums["thrown"][rows, last] += punched.float()
    return sums


def said(name: str, sums: dict) -> None:
    total = {key: value.sum(0).cpu().numpy() for key, value in sums.items()}
    for hand, kind in enumerate(("jab", "cross")):
        t = {key: value[hand] for key, value in total.items()}
        landed, thrown = max(t["landed"], 1.0), max(t["thrown"], 1.0)
        print(f"  {name}, the {kind:5}: {t['thrown']:6.0f} thrown, the arm {t['straight'] / thrown:.2f} straight at its furthest; {100 * t['landed'] / thrown:3.0f}% landed at "
              f"{t['speed'] / landed:.2f} m/s, {t['weight'] / landed:.2f} kg behind them, {t['over'] / landed:+.0f} cm over the jaw, the hips {t['hips'] / landed:+.1f} cm, "
              f"turning the head {t['turn'] / landed:.1f} rad/s; {100 * t['hard'] / landed:.0f}% past half a knockout; pay {t['pay'] / thrown:.2f} a punch, "
              f"falls {1000 * t['falls'] / thrown:.1f} a thousand", flush=True)


def search_added(args, copies, answer, whole: int) -> None:
    """The search for what to add (`Added`), as `main`'s for `Straight`'s numbers."""
    device, n, steps = copies.dev, copies.n, int(round(args.seconds * 30))
    rng = np.random.default_rng(args.seed)
    middle = Added.read(args.start, "cpu").numbers[0].numpy() if args.start else np.zeros((2, ADDED))
    # The arm and the trunk's turn are looked for farther than the back, which carries the balance.
    wide = np.tile([1.0] * 5 + [0.4] * 2, ADDED_ACTIONS)
    spread = np.tile(args.spread * wide, (2, 1))
    who = torch.randperm(n, device=device) % args.candidates
    keep = max(int(round(args.candidates * KEPT)), 2)
    began = time.perf_counter()
    for generation in range(args.generations):
        drawn = middle[:, None] + spread[:, None] * rng.standard_normal((2, args.candidates, ADDED))
        drawn[:, 0] = middle
        numbers = torch.tensor(drawn, dtype=torch.float32, device=device).permute(1, 0, 2)
        sums = play(copies, answer, Added(numbers[who]), steps)
        score = np.zeros((2, args.candidates))
        for hand in (0, 1):
            total = {key: torch.zeros(args.candidates, device=device).index_add_(0, who, sums[key][:, hand]).cpu().numpy()
                     for key in ("thrown", "pay", "falls")}
            score[hand] = (total["pay"] - FALL * total["falls"]) / np.maximum(total["thrown"], 1.0) - ADDED_WEIGHT * (drawn[hand] ** 2).sum(-1)
            best = drawn[hand, np.argsort(-score[hand])[:keep]]
            middle[hand] = 0.3 * middle[hand] + 0.7 * best.mean(0)
            spread[hand] = np.maximum(0.3 * spread[hand] + 0.7 * best.std(0), 0.03 * wide)
        print(f"{(time.perf_counter() - began) / 60:4.1f} min, generation {generation + 1}: pay a punch, the best fifth's and everyone's, the jab "
              f"{np.sort(score[0])[-keep:].mean():.2f} and {score[0].mean():.2f}, the cross {np.sort(score[1])[-keep:].mean():.2f} and "
              f"{score[1].mean():.2f}; spread {spread.mean():.2f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Added.write(args.out, middle)
    for hand, kind in enumerate(("jab", "cross")):
        for action, row in enumerate(middle[hand].reshape(ADDED_ACTIONS, -1)):
            print(f"  {kind:5} {1000 * action / 30:3.0f} ms: " + "  ".join(
                f"{name} {value:+.2f}" for name, value in zip(("shoulder", "elbow", "wrist", "pelvis", "chest", "back", "mid"), row)))
    said("its own     ", play(copies, answer, None, whole))
    said("with it     ", play(copies, answer, Added.read(args.out, device), whole))
    print(f"-> {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True, help="the AI the punches are for (a policy.pt)")
    parser.add_argument("--out", type=Path, help="where to write the punches found")
    parser.add_argument("--show", type=Path, help="only say what these punches (JSON) do, beside the AI's own")
    parser.add_argument("--folder", type=Path, help="the copy to practise on (default: the AI's own)")
    parser.add_argument("--worlds", type=int, default=2048)
    parser.add_argument("--candidates", type=int, default=48)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=4.0, help="seconds of fighting a generation")
    parser.add_argument("--spread", type=float, default=0.6, help="how far the first candidates are drawn")
    parser.add_argument("--start", type=Path, help="begin from punches found before (JSON)")
    parser.add_argument("--tired-arms", type=float, default=0.4)
    parser.add_argument("--added", action="store_true", help="search for what to add to its own answers (`Added`)")
    parser.add_argument("--slow-muscles", type=float, default=0.0, help="how much later the muscles switch on, in seconds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not (args.out or args.show):
        parser.error("--out or --show")
    device = torch.device("cuda")
    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    folder = args.folder or Path(saved["model_folder"])
    late = args.slow_muscles
    fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = 0.015 + late, (0.004 + late, 0.03 + late)
    pe.practise_as(saved)
    pe.RISES, pe.START_DOWN, pe.TIRED_ARMS = True, 0.0, args.tired_arms
    # Everyone punches, so that each candidate is judged by many.
    pe.PLAYERS = np.array([pe.RANDOM, pe.MASHING, pe.MASHING, pe.PRESSING, pe.PACED])
    from pair_gpu import PairGpu
    from ppo import Player

    copies = PairGpu(folder, args.worlds, args.seed, vary=True, pay="hard")
    player = Player(saved).to(device)

    def answer(obs):
        with torch.no_grad():
            return player(obs)

    guard = standing_aims(copies, answer)
    whole = int(6 * 30)
    if args.show:
        said("its own     ", play(copies, answer, None, whole))
        shown = Added.read(args.show, device) if args.added else Straight.read(args.show, guard)
        said("with it     " if args.added else "straight    ", play(copies, answer, shown, whole))
        return
    if args.added:
        search_added(args, copies, answer, whole)
        return
    n, steps = copies.n, int(round(args.seconds * 30))
    rng = np.random.default_rng(args.seed)
    middle = np.zeros((2, SIZE))
    own = own_answers(copies, answer)
    for hand in (0, 1):
        for part in range(len(PHASES)):
            for place, joint in enumerate(BODY):
                if joint in DRIVE:
                    low, high = copies.ranges[joint].tolist()
                    aim = float(np.arctanh(np.clip(2.0 * (DRIVE[joint] - low) / (high - low) - 1.0, -0.985, 0.985)))
                else:
                    continue
                middle[hand, len(ARM) + part * len(BODY) + place] = np.clip(aim - own[hand, part, place], -2.0, 2.0)
    if args.start:
        begun = json.loads(args.start.read_text(encoding="utf-8"))
        middle = np.array([begun["jab"], begun["cross"]])
    spread = np.full((2, SIZE), args.spread)
    # Which candidate each fighter plays: both of a world's their own.
    who = torch.randperm(n, device=device) % args.candidates
    keep = max(int(round(args.candidates * KEPT)), 2)
    began = time.perf_counter()
    for generation in range(args.generations):
        drawn = middle[:, None] + spread[:, None] * rng.standard_normal((2, args.candidates, SIZE))
        drawn[:, 0] = middle  # the middle itself, always among them
        numbers = torch.tensor(drawn, dtype=torch.float32, device=device).permute(1, 0, 2)
        sums = play(copies, answer, Straight(numbers[who], guard), steps)
        score = np.zeros((2, args.candidates))
        for hand in (0, 1):
            added = lambda key: torch.zeros(args.candidates, device=device).index_add_(0, who, sums[key][:, hand]).cpu().numpy()  # noqa: E731, B023
            thrown = np.maximum(added("thrown"), 1.0)
            score[hand] = (added("pay") - FALL * added("falls")) / thrown - WEIGHT * (drawn[hand] ** 2).sum(-1)
            best = drawn[hand, np.argsort(-score[hand])[:keep]]
            middle[hand] = 0.3 * middle[hand] + 0.7 * best.mean(0)
            spread[hand] = np.maximum(0.3 * spread[hand] + 0.7 * best.std(0), 0.05)
        print(f"{(time.perf_counter() - began) / 60:4.1f} min, generation {generation + 1}: pay a punch, the best fifth's and everyone's, the jab "
              f"{np.sort(score[0])[-keep:].mean():.2f} and {score[0].mean():.2f}, the cross {np.sort(score[1])[-keep:].mean():.2f} and "
              f"{score[1].mean():.2f}; spread {spread.mean():.2f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"from": str(args.init), "numbers": ARM, "phases": PHASES, "jab": middle[0].round(4).tolist(),
                                    "cross": middle[1].round(4).tolist()}, indent=1), encoding="utf-8")
    for hand, kind in enumerate(("jab", "cross")):
        found = Straight.arm(torch.tensor(middle[hand]))
        print(f"  the {kind}: " + ", ".join(f"{name} {float(value):.3f}" for name, value in zip(ARM, found)))
    said("its own     ", play(copies, answer, None, whole))
    said("straight    ", play(copies, answer, Straight.read(args.out, guard), whole))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
