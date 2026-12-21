"""Finds what to add to the AI's own punches so that they do more damage, in the
practice fights themselves: thousands of punches a candidate, on the GPU.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\punch_search.py --init RUN\\policy.pt --out PUNCHES.json
        [--generations 16] [--seconds 6] [--spread 0.35] [--tired-arms 0.4]

Made for the user's "increase the punching damage ... a bit more" (2026-12-21). The
AI's punches had grown faster, 4.4 to 5.9 m/s in the game's bouts, once its arms no
longer tired for nothing (`pair_env.TIRING`), and turned the struck head no harder,
10.5 rad/s a landing: the arm flicked out with less of itself behind the fist, and the
jab landed high on the head, where even 6 m/s hardly turns it. Ten million samples of
practice on pay by the turning's square, or its cube, had changed neither: a trial
move that is a little better earns a little more than its luck hides.

`teacher_search.py` looks for a punch at a fighter standing still, with aims of its
own, from the stance. Here every candidate is a set of numbers added to what the AI
answers (before the tanh) over the first two tenths of a second of a punch, `PHASES`:
to the punching arm, the back, the trunk's turns and the legs, so that the punch still
follows the head it is thrown at, from wherever it is thrown. All the candidates are
played at once, a share of the practice's fighters each, among every kind of player;
a punch is worth the square of how hard it turned the head (`pair_env.hard_share`), a
fall of its fighter within the second costs `FALL`, and an offset costs its size, a
little. The cross-entropy method keeps the best fifth of each generation and draws the
next about them; the jab and the cross are searched side by side in the same fights.

Writes what to add as JSON, for `lay_moves.py --punches` to teach the AI, and prints the
AI's punches with it and without. Read-only besides.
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

# The parts of a punch that are changed apart, by its age in seconds; and what is
# changed, by the outputs' places (`ppo.OUTS`: the 16 joints, then the pelvis's and the
# chest's turns), the punching arm's first.
PHASES = ((0.0, 0.10), (0.10, 0.20))
BODY = fe.TRUNK_PLACES + fe.LEG_PLACES + [fe.JOINTS, fe.JOINTS + 1]
SIZE = len(PHASES) * (3 + len(BODY))
# What a fall costs against a landing's pay, 100 at a knockout's turning, and what each
# unit of an offset's square costs, so that what does nothing stays as it was.
FALL, WEIGHT = 30.0, 0.02
KEPT = 0.2


def places(hand: int, device) -> torch.Tensor:
    return torch.tensor(fe.ARM_PLACES[hand] + BODY, device=device)


class Added:
    """What is added to each fighter's answers over its punches: `offsets` ((fighters or 1, hand,
    phase, part)), before the tanh."""

    def __init__(self, offsets: torch.Tensor):
        self.offsets = offsets
        self.places = [places(hand, offsets.device) for hand in (0, 1)]

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        punching, hand = copies.s["p_on"].bool().reshape(-1), copies.s["p_hand"].long().reshape(-1)
        age, answers = copies.p_age.reshape(-1), answers.clone()
        for which in (0, 1):
            for phase, (low, high) in enumerate(PHASES):
                now = punching & (hand == which) & (age >= low - 1e-6) & (age < high - 1e-6)
                answers[:, self.places[which]] += torch.where(now[:, None], self.offsets[:, which, phase], 0.0)
        return answers


def from_json(path: Path, device) -> Added:
    found = json.loads(path.read_text(encoding="utf-8"))
    return Added(torch.tensor([[found["jab"], found["cross"]]], dtype=torch.float32, device=device))


def play(copies, answer, added: Added, steps: int) -> dict:
    """`steps` actions of every fighter with `added`: for each fighter and hand its punches thrown,
    their pay, landings, landing speeds, weights and head turns, summed, and its falls soon after."""
    from ppo import engine_action

    names = list(pe.INFO_NAMES)
    at = {name: names.index(name) for name in ("punched", "landed", "landing_speed", "landing_weight", "head_turn")}
    n = copies.n
    sums = {name: torch.zeros((n, 2), device=copies.dev) for name in ("thrown", "pay", "landed", "speed", "weight", "turn", "hard", "falls")}
    last = torch.zeros(n, dtype=torch.long, device=copies.dev)
    since = torch.full((n,), 99, dtype=torch.long, device=copies.dev)
    rows = torch.arange(n, device=copies.dev)
    obs = copies.obs.reshape(n, fe.OBS).clone()
    for _ in range(steps):
        obs, _pay, fell, _out, _final, info = copies.step(engine_action(torch.tanh(added.over(obs, answer(obs), copies))))
        # (A landing is told of its own punch: the hand as it was.)
        landed, turn = info[:, at["landed"]], info[:, at["head_turn"]]
        for name, value in (("landed", landed), ("speed", landed * info[:, at["landing_speed"]]), ("weight", landed * info[:, at["landing_weight"]]),
                            ("turn", landed * turn), ("hard", landed * (turn >= pe.KNOCKOUT_TURN / 2)),
                            ("pay", landed * 100.0 * (turn / pe.KNOCKOUT_TURN).clamp(max=1.0) ** 2), ("falls", (fell & (since < 30)).float())):
            sums[name][rows, last] += value
        punched = info[:, at["punched"]] > 0
        last = torch.where(punched, copies.s["p_hand"].long().reshape(-1), last)
        since = torch.where(punched, 0, since + 1)
        sums["thrown"][rows, last] += punched.float()
    return sums


def said(name: str, sums: dict) -> None:
    total = {key: value.sum(0).cpu().numpy() for key, value in sums.items()}
    for hand, kind in enumerate(("jab", "cross")):
        t = {key: value[hand] for key, value in total.items()}
        landed = max(t["landed"], 1.0)
        print(f"  {name}, the {kind:5}: {t['thrown']:6.0f} thrown, {100 * t['landed'] / max(t['thrown'], 1):3.0f}% landed at {t['speed'] / landed:.2f} m/s, "
              f"{t['weight'] / landed:.2f} kg behind them, turning the head {t['turn'] / landed:.1f} rad/s; {100 * t['hard'] / landed:.0f}% past half "
              f"a knockout; pay {t['pay'] / max(t['thrown'], 1):.2f} a punch, falls {1000 * t['falls'] / max(t['thrown'], 1):.1f} a thousand", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True, help="the AI whose punches to better (a policy.pt)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folder", type=Path, help="the copy to practise on (default: the AI's own)")
    parser.add_argument("--worlds", type=int, default=2048)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--generations", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=6.0, help="seconds of fighting a generation")
    parser.add_argument("--spread", type=float, default=0.35, help="how far the first candidates are drawn")
    parser.add_argument("--start", type=Path, help="begin from what was found before (JSON)")
    parser.add_argument("--tired-arms", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda")
    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    folder = args.folder or Path(saved["model_folder"])
    fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = 0.015, (0.004, 0.03)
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

    copies.reset()
    n, steps = copies.n, int(round(args.seconds * 30))
    rng = np.random.default_rng(args.seed)
    parts = 3 + len(BODY)
    middle = np.zeros((2, SIZE))
    if args.start:
        begun = json.loads(args.start.read_text(encoding="utf-8"))
        middle = np.array([begun["jab"], begun["cross"]]).reshape(2, SIZE)
    spread = np.full((2, SIZE), args.spread)
    # Which candidate each fighter plays: both of a world's their own.
    who = torch.randperm(n, device=device) % args.candidates
    keep = max(int(round(args.candidates * KEPT)), 2)
    began = time.perf_counter()
    for generation in range(args.generations):
        drawn = middle[:, None] + spread[:, None] * rng.standard_normal((2, args.candidates, SIZE))
        drawn[:, 0] = middle  # the middle itself, always among them
        offsets = torch.tensor(drawn, dtype=torch.float32, device=device).reshape(2, args.candidates, len(PHASES), parts).permute(1, 0, 2, 3)
        sums = play(copies, answer, Added(offsets[who]), steps)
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
    found = {kind: middle[hand].reshape(len(PHASES), parts).round(4).tolist() for hand, kind in enumerate(("jab", "cross"))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"from": str(args.init), "phases": PHASES, **found}, indent=1), encoding="utf-8")
    whole = int(20 * 30)
    said("as it was  ", play(copies, answer, Added(torch.zeros((1, 2, len(PHASES), parts), device=device)), whole))
    said("with it    ", play(copies, answer, from_json(args.out, device), whole))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
