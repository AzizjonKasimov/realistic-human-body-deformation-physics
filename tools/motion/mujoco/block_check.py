"""What a guard is worth in the practice: punches and kicks hammered at one who blocks, and at one who only stands there:

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\block_check.py RUN\\policy.pt [RUN2\\policy.pt ...]
        [--striker RUN3\\policy.pt] [--folder COPY] [--worlds 1024] [--seconds 8] [--held 0]

In every world the second fighter, moved by `--striker` (default: the first AI named), steps into reach and strikes as soon as
his last blow is over, with punches, with kicks, or with both by turns; the first, moved by each AI in turn, holds the block's key all
the time (`pair_env.BLOCKS`), or, for what it saves, nothing. Blows hurt as in the game (`pair_env.HURTS`). It tells, for a minute of
his on his feet, how many punches land on his head and how hard they turn it, how many his arms stop, how many kicks drive
enough into his belly or chest to hurt and how much those that land drive in, how much goes into his arms, how many he feels,
through his arms too (`pair_env.KICK_THROUGH`), and how much a kick hurts on average, as a share of what the hardest one does,
how often he goes down, how much strength his arms have left, and how far he stands off the place where the key found him. `--held S` has the block's key let go for half a second after every S seconds.

An AI named `RUN\\policy.pt+SCHOOL\\policy.pt` is the first with what the second, a learner for the block alone
(`ppo.py --block-school`), answers while it blocks. About 10 seconds an AI.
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
from lay_moves import Blocker, practise_kicks  # noqa: E402
from ppo import Player, engine_action  # noqa: E402

# How many actions the fighters settle in before anything counts, and how near the striker comes to strike.
SETTLE, NEAR = 15, {"punches": 0.52, "kicks": 0.62, "both": 0.55}


@torch.no_grad()
def strikes_at(copies, his, strikers, what: str, blocks: bool, actions: int, held: float) -> dict[str, float]:
    """What `strikers`' blows `what` do to fighters moved by `his` who block, or stand."""
    at = {name: i for i, name in enumerate(pe.INFO_NAMES)}
    first = torch.arange(copies.n, device=copies.dev) % 2 == 0
    obs, count = copies.reset(), {}
    add = lambda name, value: count.__setitem__(name, count.get(name, 0.0) + float(value))  # noqa: E731
    n = torch.zeros(copies.W, dtype=torch.long, device=copies.dev)
    was_on, before = torch.zeros(copies.W, dtype=torch.bool, device=copies.dev), torch.zeros((copies.W, 5), device=copies.dev)
    for t in range(actions):
        copies.player[:] = pe.IDLE
        hips = copies.t_xpos[:, copies.hips_site, 0]
        apart = (hips[:, 1] - hips[:, 0]) / copies.H
        s, near = copies.s, apart < NEAR[what]
        free = ~(s["p_on"].bool() | s["k_on"].bool())[:, 1] & ~copies.floored.any(1) & (t > 6)
        kicks = {"punches": torch.zeros_like(near), "kicks": torch.ones_like(near), "both": n % 3 == 2}[what]
        key = torch.where(kicks, pe.KICK_KEY, torch.where(n % 2 == 0, pe.JAB_KEY, pe.CROSS_KEY))
        strikes = free & near & (copies.punch_key[:, 1] == pe.NO_KEY)
        copies.punch_key[:, 1] = torch.where(strikes, key, copies.punch_key[:, 1])
        n += strikes
        copies.walk_key[:, 1] = torch.where(free & ~near & (copies.walk_left[:, 1] <= 0.9), pe.IN_KEY, copies.walk_key[:, 1])
        off = held > 0.0 and (t / 30.0) % (held + 0.5) >= held
        copies.block_left[:, 0] = 1.0 if blocks and not off else 0.0
        answers = torch.where(first[:, None], his(obs), strikers(obs))
        down = copies.floored[:, 0].clone()
        obs, *_rest, info = copies.step(engine_action(torch.tanh(answers)))
        info = info.reshape(copies.W, 2, -1)
        # A kick's hit as it is over, by the next key too, which the practice's info leaves out.
        on, most = s["k_on"][:, 1] > 0, s["k_most"][:, 1]
        now = torch.cat([s["k_landed"][:, 1:2].float(), most], dim=1)
        over = was_on & (~on | (info[:, 1, at["kicked"]] > 0))
        landed, hit, low, *arms = before.T
        was_on, before = on, now
        if t < SETTLE:
            continue
        up = ~down
        add("minutes", up.sum() / 1800.0)
        add("punches", info[:, 1, at["punched"]][up].sum())
        add("head", (info[:, 1, at["landed"]][up] > 0).sum())
        add("turn", info[:, 1, at["head_turn"]][up].sum())
        add("hard", (info[:, 1, at["head_turn"]][up] >= 15.0).sum())
        add("stopped", info[:, 1, at["guard_hit"]][up].sum())
        add("kicks", over.sum())
        add("landed", (over & (landed > 0)).sum())
        add("joules", torch.where(over & (landed > 0), hit, 0.0).sum())
        add("hurt", (over & (landed > 0) & (hit >= pe.BODY_FELT)).sum())
        add("low", (over & (landed > 0) & (low >= 20.0)).sum())
        add("arms", torch.where(over, sum(arms), 0.0).sum())
        felt = hit + (pe.KICK_THROUGH * sum(arms)).clamp(max=pe.KICK_THROUGH_MOST)
        add("felt", (over & (felt >= pe.BODY_FELT)).sum())
        add("hurts", torch.where(over, ((felt - pe.BODY_FELT) / (pe.BODY_FULL - pe.BODY_FELT)).clamp(0.0, 1.0), 0.0).sum())
        add("downs", (copies.floored[:, 0] & ~down).sum())
        add("left", copies.arms_left[:, 0][up].mean(-1).sum())
        add("ups", up.sum())
        add("off", (copies.place - copies._stands_at(copies.t_xpos))[:, 0][up].abs().sum())
        add("lean", obs[first][up, fe.LEANS + 1].sum())
        add("hips", obs[first][up, fe.HIPS].sum())
    return count


def told(c: dict[str, float]) -> str:
    m = max(c["minutes"], 1e-9)
    of = lambda part, whole: part / max(whole, 1.0)  # noqa: E731
    said = []
    if c["punches"]:
        said.append(f"{c['punches'] / m:3.0f} punches a minute: {100 * of(c['head'], c['punches']):3.0f}% on the head, {of(c['turn'], c['head']):4.1f} rad/s "
                    f"({c['hard'] / m:4.1f} a minute over 15), {100 * of(c['stopped'], c['punches']):3.0f}% stopped by his arms")
    if c["kicks"]:
        said.append(f"{c['kicks'] / m:3.0f} kicks: {100 * of(c['landed'], c['kicks']):3.0f}% land with {of(c['joules'], c['landed']):3.0f} J, {c['hurt'] / m:4.1f} a minute hurt, "
                    f"{c['low'] / m:3.1f} low, {of(c['arms'], c['kicks']):3.0f} J into his arms, {100 * of(c['felt'], c['kicks']):3.0f}% felt, "
                    f"{100 * of(c['hurts'], c['kicks']):4.1f}% of the most one can hurt")
    return (f"{'; '.join(said)}; he goes down {c['downs'] / m:4.1f} times a minute; arms at {100 * c['left'] / c['ups']:3.0f}%, "
            f"chest {np.degrees(c['lean'] / c['ups']):+.0f} degrees, hips {c['hips'] / c['ups']:.2f}, {c['off'] / c['ups']:.2f} off his place")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ais", nargs="+")
    p.add_argument("--striker", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--held", type=float, default=0.0)
    args = p.parse_args()
    practise_kicks()
    pe.HURTS, pe.BLOCKS, pe.ONE_PUNCH = 1.0, True, False
    from pair_gpu import PairGpu

    named = [[Path(part) for part in ai.split("+")] for ai in args.ais]
    saved = torch.load(named[0][0], map_location="cpu", weights_only=False)
    copies = PairGpu(args.folder or Path(saved["model_folder"]), args.worlds, 0, vary=True, pay="hard")

    def playing(paths):
        base = Player(torch.load(paths[0], map_location="cpu", weights_only=False)).to(copies.dev)
        if len(paths) == 1:
            return base
        blocker = Blocker(paths[1], copies.dev)
        return lambda obs: blocker.over(obs, base(obs), copies)

    strikers = playing([args.striker] if args.striker else named[0][:1])
    actions = SETTLE + round(args.seconds / fe.ACTION_SECONDS)
    for index, paths in enumerate(named):
        his, name = playing(paths), "+".join(path.parent.name for path in paths)
        print(f"{name}, {args.worlds} fights of {args.seconds:.0f} s each:")
        for what in NEAR:
            for blocks in (False, True):
                torch.manual_seed(1)
                print(f"  {what:7s} at one who {'blocks' if blocks else 'stands'}: {told(strikes_at(copies, his, strikers, what, blocks, actions, args.held))}", flush=True)


if __name__ == "__main__":
    main()
