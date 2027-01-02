"""What an AI does to one who is down, in the practice: it walks up to him and strikes at him there, again and again:

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\fallen_check.py RUN\\policy.pt [RUN2\\policy.pt ...]
        [--folder COPY] [--worlds 1024] [--near 0.35 0.2 0.5] [--limp 2.0]

In every world the first fighter lies on the floor, limp for `--limp` seconds, as one knocked out does in the game, or with
`--falls` stands before the other and is knocked out there as the try begins, falling back before his eyes; then he
gets up by his AI; the second walks in on him until his middle (`pair_env.FALLEN_NEAR`) is as near as `--near` says, in body
heights, and then hammers kicks, or punches, or, `--away`, steps away from him again and again. Blows hurt as in the game. It tells, until
the first stands again: how long that took,
how far off the other's middle the second came at the nearest, how often he fell, how many of his kicks land, what they drive
into the belly or chest and how many hurt or land low, and how many of his punches land on the head and how hard they turn it, both by
how high the head was as the blow began; how far he goes from where he struck first, as he strikes, and how far back he gets, told to
step away, in one, two and three seconds. An AI named `RUN\\policy.pt+SCHOOL\\policy.pt` is the first with what the second, a learner for this alone
(`ppo.py --fallen-school`), answers laid over its own. About 6 seconds an AI and distance.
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
from lay_moves import Over, practise_kicks  # noqa: E402
from ppo import Player, engine_action  # noqa: E402

# The heights of his head that the punches at it are told by, in body heights.
HIGH = (0.2, 0.4, 0.6)
ACTIONS = 200


@torch.no_grad()
def struck(copies, ai, kicks: bool, near: float, limp: float, mashed: bool, falls: bool, away: bool = False) -> str:
    at = {name: i for i, name in enumerate(pe.INFO_NAMES)}
    W, dev = copies.W, copies.dev
    obs = copies.reset()
    copies.limp_left[:, 0] = 0.0 if falls else limp
    model = copies.mjm
    back_at = int(model.jnt_dofadr[model.joint("root_x").id])
    zero = lambda *shape: torch.zeros((*shape,), device=dev)  # noqa: E731
    watched, up_after = torch.ones(W, dtype=torch.bool, device=dev), zero(W)
    nearest, fell, n = zero(W) + 9.0, zero(W) > 0, 0
    thrown, landed, turned = zero(len(HIGH) + 1), zero(len(HIGH) + 1), zero(len(HIGH) + 1)
    sums = zero(6)
    # By the height of his head: kicks over, those that landed, their joules, and how many of them hurt.
    of_kicks, hardest = zero(4, len(HIGH) + 1), []
    was_on, before = zero(W) > 0, zero(W, 5)
    edges, high_then = torch.tensor(HIGH, device=dev), zero(W)
    # Where he stood as he struck first, or turned to go, how long ago that was, and how far from there he is after each second.
    from_there, since, went = zero(W), zero(W) - 1.0, [[] for _ in range(3)]
    for t in range(ACTIONS):
        copies.player[:] = pe.IDLE
        if falls and t == 12:
            # Out, and pushed back as he goes, as a blow does (the engine's `drop_fighter`).
            copies.limp_left[:, 0] = limp
            copies.t_qvel[:, back_at] -= (0.9 + 0.6 * torch.rand(W, device=dev)) * float(copies.facing[0])
        X = copies.t_xpos
        off = copies._to_his_middle(X)[:, 1]
        high = X[:, copies.upright[0, 1], 2] / copies.H
        s = copies.s
        me_up = ~copies.floored[:, 1] & (not falls or t > 27)
        nearest = torch.where(watched & me_up, torch.minimum(nearest, off.abs()), nearest)
        free = ~(s["p_on"].bool() | s["k_on"].bool())[:, 1] & me_up & watched & (copies.punch_key[:, 1] == pe.NO_KEY)
        strikes = free & (off < near + 0.04)
        stands = copies._stands_at(X)[:, 1]
        first = (since < 0) & strikes
        from_there, since = torch.where(first, stands, from_there), torch.where(first, 0.0, torch.where(since >= 0, since + 1.0, since))
        for second, far in enumerate(went):
            far.append((stands - from_there)[watched & me_up & (since == 30.0 * (second + 1))])
        if away:
            free, strikes = free & (since < 0), strikes & False
        key = pe.KICK_KEY if kicks else (pe.JAB_KEY if n % 2 else pe.CROSS_KEY)
        n += 1
        copies.punch_key[:, 1] = torch.where(strikes, key, copies.punch_key[:, 1])
        again = copies.walk_left[:, 1] <= (0.9 if mashed else 0.0)
        copies.walk_key[:, 1] = torch.where(free & ~strikes & again, pe.IN_KEY, copies.walk_key[:, 1])
        if away:
            copies.walk_key[:, 1] = torch.where((since >= 0) & me_up & watched & again, pe.OUT_KEY, copies.walk_key[:, 1])
        obs, *_rest, info = copies.step(engine_action(torch.tanh(ai(obs))))
        info = info.reshape(W, 2, -1)[:, 1]
        place = torch.bucketize(high_then, edges)
        began, hit = info[:, at["punched"]] > 0, (info[:, at["landed"]] > 0) & watched
        landed.index_add_(0, place, hit.float())
        turned.index_add_(0, place, torch.where(hit, info[:, at["head_turn"]], 0.0))
        high_then = torch.where(began | (info[:, at["kicked"]] > 0), high, high_then)
        thrown.index_add_(0, torch.bucketize(high_then, edges), (began & watched).float())
        kicked_at = place
        on, most = s["k_on"][:, 1] > 0, s["k_most"][:, 1]
        now = torch.cat([s["k_landed"][:, 1:2].float(), most], dim=1)
        over = was_on & (~on | (info[:, at["kicked"]] > 0)) & watched
        was_landed, drove, low, *_arms = before.T
        was_on, before = on, now
        done = over & (was_landed > 0)
        sums += torch.stack([over.sum(), done.sum(), torch.where(done, drove, 0.0).sum(), (done & (drove >= pe.BODY_FELT)).sum(),
                             (done & (low >= 20.0)).sum(), watched.sum() / 30.0])
        hurt = done & (drove >= pe.BODY_FELT)
        for row, what in enumerate((over, done, torch.where(done, drove, 0.0), hurt)):
            of_kicks[row].index_add_(0, kicked_at, what.float())
        hardest.append(drove[done])
        fell |= watched & copies.floored[:, 1]
        up = ~copies.floored[:, 0] & (not falls or t > 27)
        up_after = torch.where(watched & up, (t + 1) / 30.0, up_after)
        watched &= ~up
    of = lambda part, whole: float(part) / max(float(whole), 1.0)  # noqa: E731
    stood = up_after > 0
    line = (f"he stands again in {100 * float(stood.float().mean()):3.0f}% after {float(up_after[stood].median()) if stood.any() else float('nan'):.1f} s; the other came as near as "
            f"{float(nearest.median()):.2f} (a tenth no nearer than {float(nearest.quantile(0.9)):.2f}) and fell in {100 * float(fell.float().mean()):2.0f}%; ")
    went = [torch.cat(far) for far in went]
    line += "after 1, 2, 3 s " + " ".join(f"{float(far.median()):+.2f}" if len(far) else "-" for far in went) + " from there; "
    if away:
        return line
    names = [f"under {HIGH[0]}"] + [f"{a} to {b}" for a, b in zip(HIGH, HIGH[1:])] + [f"over {HIGH[-1]}"]
    if kicks:
        joules = torch.cat(hardest) if hardest else zero(1)
        return line + (f"{of(sums[0], W):.1f} kicks each, {100 * of(sums[1], sums[0]):3.0f}% land with {of(sums[2], sums[1]):3.0f} J (a tenth over "
                       f"{float(joules.quantile(0.9)) if len(joules) else 0.0:.0f}), {100 * of(sums[3], sums[0]):2.0f}% hurt, {100 * of(sums[4], sums[0]):2.0f}% low; by his head's height: "
                       + ", ".join(f"{name} {int(n)}: {100 * of(l, n):2.0f}% land, {of(j, l):3.0f} J, {100 * of(h, n):2.0f}% hurt" for name, (n, l, j, h) in zip(names, of_kicks.T.tolist())))
    return line + f"{of(thrown.sum(), W):.1f} punches each, {100 * of(landed.sum(), thrown.sum()):2.0f}% on the head; by its height: " + ", ".join(
        f"{name} {100 * of(landed[i], thrown[i]):2.0f}% of {int(thrown[i])} at {of(turned[i], landed[i]):.0f} rad/s" for i, name in enumerate(names))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ais", nargs="+")
    p.add_argument("--folder", type=Path)
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument("--near", type=float, nargs="*", default=[0.35])
    p.add_argument("--limp", type=float, default=2.0)
    p.add_argument("--falls", action="store_true", help="the first stands, and is knocked out before the other's eyes")
    p.add_argument("--away", action="store_true", help="tell too how far he gets from him, told to step away")
    p.add_argument("--mashed", action="store_true", help="press the step's key again 0.6 s after the last, not once that step is over, as the game does")
    args = p.parse_args()
    practise_kicks()
    pe.HURTS, pe.HIT_THE_FALLEN, pe.BLOCKS = 1.0, True, True
    # (The first lies, the second stands: the tries are begun so below, as far apart as a man who is hit falls in the game.)
    pe.START_DOWN, pe.START_HALFWAY, pe.FALLEN_APART = 1e-9, 0.0, (0.60, 1.20)
    if args.falls:
        pe.START_SPACINGS = (0.50, 0.55, 0.60)
    from pair_gpu import PairGpu

    named = [[Path(part) for part in ai.split("+")] for ai in args.ais]
    saved = torch.load(named[0][0], map_location="cpu", weights_only=False)
    copies = PairGpu(args.folder or Path(saved["model_folder"]), args.worlds, 0, vary=True, pay="hard")
    # Only the first of each world begins lying.
    # (The tensor is made once: an action's recorded graph cannot fetch one from the CPU.)
    uniform, only = copies._uniform, torch.tensor([0.0, 1.0], device=copies.dev)

    def drawn(*shape, low=0.0, high=1.0):
        out = uniform(*shape, low=low, high=high)
        return out * (1.0 if args.falls else only) if shape == (copies.W, 2) and (low, high) == (0.0, 1.0) else out

    copies._uniform = drawn
    for paths in named:
        ai = Player(torch.load(paths[0], map_location="cpu", weights_only=False)).to(copies.dev)
        if len(paths) > 1:
            base, over = ai, Over(paths[1], copies.dev)
            ai = lambda obs, base=base, over=over: over.over(obs, base(obs), copies)  # noqa: E731
        print("+".join(path.parent.name for path in paths) + ":")
        for near in args.near:
            for name in ("kicks", "punches") + ("away",) * args.away:
                torch.manual_seed(1)
                told = struck(copies, ai, name == "kicks", near, args.limp, args.mashed, args.falls, name == "away")
                print(f"  {name} from {near:.2f}: {told}", flush=True)


if __name__ == "__main__":
    main()
