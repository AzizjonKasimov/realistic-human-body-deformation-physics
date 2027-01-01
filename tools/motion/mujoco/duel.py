"""Two AIs against each other in the practice, whole fights, and what the strikes of each do to the other:

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\duel.py RUN\\policy.pt RUN2\\policy.pt [RUN3\\policy.pt ...]
        [--worlds 1024] [--seconds 10] [--folder COPY]

The first AI named is set against itself and against each of the others, blows hurting as in the game
(`pair_env.HURTS`), twice: both told by random keys, and then one told to kick and kick again, from where a kick
lands (`pair_env.KICKER`, a player who hammers KICK), at one who punches, steps and kicks at a person's pace. For
each pair it tells, of each against the other, how many of its kicks land, below the belt, how hard, and how many a
minute hurt (`pair_env.BODY_FELT`); the same of its punches at the head; and how often the other goes down. And how
each stands while nobody strikes, since an AI could keep out of blows by standing in a way nobody fights in. Half of
the fights have the first AI on the left. About 10 seconds a pair.

An AI that learns with others like it gets better at landing its strikes as they get better at avoiding them, so its
own practice does not say whether it learned to defend itself: an older AI's strikes at it do (2027-01-01).

An AI named `RUN\\policy.pt+SCHOOL\\policy.pt` is the first with what the second, a learner for getting out of a kick's way
alone (`ppo.py --guard-school`), answers laid over its own.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402
from lay_moves import Guard, practise_kicks  # noqa: E402
from ppo import Player, engine_action, is_down  # noqa: E402

# How many actions the fighters have to settle in before what they do counts.
SETTLE = 15
COUNTS = ("kicks", "kicks landed", "low", "joules", "hurt", "punches", "punches landed", "turn", "dazed", "downs", "falls",
          "calm", "lean", "hips", "seconds")


@torch.no_grad()
def fight(copies, answers, players, actions: int) -> torch.Tensor:
    """What each fighter did in `actions` actions, a row each of `COUNTS`: its own strikes, how often it went down
    (`downs`) and that by no blow (`falls`), and how it stood on its feet with nobody striking."""
    at = {name: i for i, name in enumerate(pe.INFO_NAMES)}
    sums = torch.zeros((copies.n, len(COUNTS)), device=copies.dev)
    obs = copies.reset()
    was_on, was_down = torch.zeros((2, copies.n), dtype=torch.bool, device=copies.dev)
    done = torch.zeros((copies.n, 3), device=copies.dev)
    for t in range(actions):
        copies.player[:] = players
        obs, *_rest, info = copies.step(engine_action(torch.tanh(answers(obs))))
        begins = info[:, at["kicked"]] > 0
        on = copies.s["k_on"].reshape(-1) > 0
        now = torch.stack([copies.s["k_landed"].reshape(-1).float(), *copies.s["k_most"][..., :2].reshape(-1, 2).T], dim=1)
        # (A kick is over as the next key cuts it short, too, which the practice's info leaves out.)
        over = was_on & (begins | ~on)
        landed, hit, low = torch.where(begins[:, None], done, now).T
        landed = over & (landed > 0)
        fair = landed & (hit >= low)
        was_on, done = on, now
        down = is_down(obs)[:, 0]
        went = down & ~was_down
        was_down = down
        striking = (on | (copies.s["p_on"].reshape(-1) > 0)).reshape(-1, 2).any(1).repeat_interleave(2)
        calm = ~down & ~striking & (obs[:, fe.MOVE + fe.STAND] > 0.5)
        punched, turn = info[:, at["landed"]] > 0, info[:, at["head_turn"]]
        if t < SETTLE:
            continue
        sums += torch.stack([over, landed, landed & ~fair, torch.where(fair, hit, 0.0), fair & (hit >= pe.BODY_FELT),
                             info[:, at["punched"]], punched, torch.where(punched, turn, 0.0),
                             punched & (turn >= pe.ROCK_EVEN_ODDS), went, went & (info[:, at["hurt_fell"]] < 0.5),
                             calm, torch.where(calm, obs[:, fe.LEANS + 1], 0.0), torch.where(calm, obs[:, fe.HIPS], 0.0),
                             torch.full_like(hit, fe.ACTION_SECONDS)], dim=1).float()
    return sums


def told(mine: np.ndarray, his: np.ndarray) -> str:
    """What fighters with the summed counts `mine` did to the ones with `his`."""
    me, he = dict(zip(COUNTS, mine)), dict(zip(COUNTS, his))
    minutes = me["seconds"] / 60.0
    of = lambda part, whole: part / max(whole, 1.0)  # noqa: E731
    return (f"{me['kicks'] / minutes:4.1f} kicks a minute, {100 * of(me['kicks landed'], me['kicks']):3.0f}% land "
            f"({100 * of(me['low'], me['kicks landed']):2.0f}% of those low), {of(me['joules'], me['kicks landed'] - me['low']):3.0f} J, "
            f"{me['hurt'] / minutes:4.1f} a minute hurt; {me['punches'] / minutes:4.1f} punches, "
            f"{100 * of(me['punches landed'], me['punches']):2.0f}% land, {of(me['turn'], me['punches landed']):4.1f} rad/s, "
            f"{me['dazed'] / minutes:3.1f} a minute daze; the other goes down {he['downs'] / minutes:3.1f} times a minute "
            f"({he['falls'] / minutes:3.1f} by himself)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ais", nargs="+")
    p.add_argument("--folder", type=Path, help="the copy to play on (default: the first AI's own)")
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--seconds", type=float, default=10.0)
    args = p.parse_args()
    practise_kicks()
    pe.HURTS = 1.0
    from pair_gpu import PairGpu

    named = [[Path(part) for part in ai.split("+")] for ai in args.ais]
    saved = [torch.load(paths[0], map_location="cpu", weights_only=False) for paths in named]
    copies = PairGpu(args.folder or Path(saved[0]["model_folder"]), args.worlds, 0, vary=True, pay="hard")

    def playing(each, paths):
        base = Player(each).to(copies.dev)
        if len(paths) == 1:
            return base
        guard = Guard(paths[1], copies.dev)
        return lambda obs: guard.over(obs, base(obs), copies)

    ais = [playing(each, paths) for each, paths in zip(saved, named)]
    names = ["+".join(path.parent.name for path in paths) for paths in named]
    world, side = torch.arange(copies.n, device=copies.dev) // 2, torch.arange(copies.n, device=copies.dev) % 2
    # The first AI stands on the left in every other world.
    is_first = (side == world % 2)
    for index, ai in enumerate(ais):
        answers = lambda obs: torch.where(is_first[:, None], ais[0](obs), ai(obs))  # noqa: E731,B023
        print(f"{names[0]} and {names[index]}, {args.worlds} fights of {args.seconds:.0f} s:")
        for kicker, how in ((None, "random keys"), (True, "one hammers KICK"), (False, "one hammers KICK")):
            if index == 0 and kicker is False:
                continue
            torch.manual_seed(1)
            if kicker is None:
                players = torch.full_like(copies.player, pe.RANDOM)
            else:
                players = torch.where(is_first == kicker, pe.KICKER, pe.PACED).reshape(copies.player.shape)
            sums = fight(copies, answers, players, SETTLE + round(args.seconds / fe.ACTION_SECONDS))
            first, other = (sums[rows].sum(0).cpu().numpy() for rows in (is_first, ~is_first))
            sides = [(names[0], first, names[index], other), (names[index], other, names[0], first)]
            if kicker is not None:
                sides = [sides[0 if kicker else 1]]
            elif index == 0:
                sides = [(names[0], first + other, names[0], first + other)]
            for me, mine, he, his in sides:
                print(f"  {how}, {me} at {he}: {told(mine, his)}", flush=True)
            if kicker is None:
                for name, mine in ((names[0], first), (names[index], other))[0 if index else 1:]:
                    of = dict(zip(COUNTS, mine))
                    print(f"    {name} stands, nobody striking: chest {np.degrees(of['lean'] / of['calm']):+.0f} degrees from upright, "
                          f"hips {of['hips'] / of['calm']:.3f} up")


if __name__ == "__main__":
    main()
