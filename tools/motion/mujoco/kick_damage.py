"""What an AI's kicks do in the practice, by where on the other they land:

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\kick_damage.py RUN\\policy.pt [RUN2\\policy.pt ...]
        [--folder COPY] [--worlds 1024] [--fighter RUN3\\policy.pt]

One kick for the first fighter of each world, its body varied as in practice and no trial noise, half of
them at one who stands still and half at one who moves and punches, then by how far apart they stood: how
many land and where (the belly and the chest, below the belt, the head), the energy driven into each
(`pair_env.KICK_FULL_HIT`), how many push him below the belt at any time (`pair_env.FOUL`), how fast the
foot came and how high it touched, how soon after that both feet stand again, and who falls. With `--fighter` the AI named first is a learner for the
kicks alone (`ppo.py --kick-school`), and this one does the rest. About 20 seconds an AI.

Where a kick lands is what practice pays by: an AI paid by how hard it pushed him, from the hips up, kicked
the front of his shorts (the user, 2027-01-01: "sometimes the fighters kick in genital areas").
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
from lay_moves import Kicker, practise_kicks  # noqa: E402
from ppo import Player, engine_action  # noqa: E402

# When the kick's key comes, in actions, and how long it is watched.
SETTLE, WATCH = 12, 48
# A push below the belt that counts, in newton seconds.
FELT = 5.0
# How far apart they stand, hips to hips, in body heights.
SPACINGS = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


@torch.no_grad()
def kicks_of(copies, ai) -> dict[str, np.ndarray]:
    """One kick of each world's first fighter, answered by `ai`: what the practice's info says of it."""
    at = {name: i for i, name in enumerate(pe.INFO_NAMES)}
    W = copies.W
    obs = copies.reset()
    copies.player[:, 0] = pe.IDLE
    copies.player[::2, 1] = pe.IDLE
    names = ("kick_landed", "kick_hit", "kick_low", "kick_foul", "kick_push", "kick_speed", "kick_up", "kick_fell",
             "kick_over", "kick_back")
    out = {name: torch.zeros(W, device=copies.dev) for name in names}
    out |= {"felled": torch.zeros(W, device=copies.dev), "head": torch.zeros(W, device=copies.dev)}
    for t in range(SETTLE + WATCH):
        if t == SETTLE:
            copies.punch_key[:, 0] = pe.KICK_KEY
            hips = copies.t_xpos[:, copies.hips_site, 0]
            out["apart"] = (hips[:, 1] - hips[:, 0]) / copies.H
        obs, *_rest, info = copies.step(engine_action(torch.tanh(ai(obs))))
        info = info.reshape(W, 2, -1)
        if t >= SETTLE:
            for name in names:
                out[name] += info[:, 0, at[name]]
            out["felled"] += info[:, 1, at["kick_felled"]]
            out["head"] = torch.maximum(out["head"], copies.s["k_headed"][:, 0].float())
    return {name: value.cpu().numpy() for name, value in out.items()}


def said(r: dict[str, np.ndarray], rows) -> str:
    of = {name: value[rows] for name, value in r.items()}
    landed = of["kick_landed"] > 0
    head = landed & (of["head"] > 0)
    low = landed & ~head & (of["kick_low"] > of["kick_hit"])
    body = landed & ~head & ~low
    share = lambda which: 100.0 * which.mean()  # noqa: E731
    middle = lambda name, which: float(np.median(of[name][which])) if which.any() else float("nan")  # noqa: E731
    most = lambda name, which: float(np.percentile(of[name][which], 90)) if which.any() else float("nan")  # noqa: E731
    over = of["kick_over"] > 0
    return (f"lands {share(landed):3.0f}%: belly and chest {share(body):3.0f}%, below the belt {share(low):3.0f}%, head {share(head):3.0f}%; "
            f"a landing drives {middle('kick_hit', landed):4.0f} J into the belly and chest (the hardest tenth {most('kick_hit', landed):.0f}) and "
            f"{middle('kick_low', landed):4.0f} below the belt, {share(landed & (of['kick_foul'] > FELT)):2.0f}% push him there, first touch {middle('kick_up', landed):.2f} up at {middle('kick_speed', landed):4.1f} m/s, "
            f"{middle('kick_push', landed):.0f} N s; both feet stand {middle('kick_back', over):.2f} s after it (the latest tenth {most('kick_back', over):.2f}); the kicker falls {share(of['kick_fell'] > 0):2.0f}%, he {share(of['felled'] > 0):2.0f}%")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ais", type=Path, nargs="+")
    p.add_argument("--folder", type=Path, help="the copy to play on (default: each AI's own)")
    p.add_argument("--fighter", type=Path, help="the AI that does all but the kicks")
    p.add_argument("--worlds", type=int, default=1024)
    args = p.parse_args()
    practise_kicks()
    pe.START_SPACINGS = SPACINGS
    from pair_gpu import PairGpu

    made = {}
    for path in args.ais:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        folder = args.folder or Path(saved["model_folder"])
        if folder not in made:
            made = {folder: PairGpu(folder, args.worlds, 0, vary=True, pay="hard")}
        copies = made[folder]
        torch.manual_seed(0)
        if args.fighter:
            rest = Player(torch.load(args.fighter, map_location="cpu", weights_only=False)).to(copies.dev)
            kicker = Kicker(path, copies.dev)
            ai = lambda obs: kicker.over(obs, rest(obs), copies)  # noqa: E731
        else:
            ai = Player(saved).to(copies.dev)
        r = kicks_of(copies, ai)
        still = np.arange(args.worlds) % 2 == 0
        print(f"{path.parent.name}, {args.worlds} kicks:")
        print(f"  at one who stands: {said(r, still)}")
        print(f"  at one who fights: {said(r, ~still)}")
        # (By how far apart they stood as the key came, hips to hips.)
        for near, far in zip((0.0, 0.48, 0.56, 0.64), (0.48, 0.56, 0.64, 1.0)):
            rows = (r["apart"] >= near) & (r["apart"] < far)
            if rows.sum() >= 20:
                print(f"  from {max(near, 0.38):.2f} to {min(far, 0.75):.2f}: {said(r, rows)}", flush=True)


if __name__ == "__main__":
    main()
