"""What an AI's kicks do in the practice, by where on the other they land:

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\kick_damage.py RUN\\policy.pt [RUN2\\policy.pt ...]
        [--folder COPY] [--worlds 1024] [--fighter RUN3\\policy.pt]

One kick for the first fighter of each world, its body varied as in practice and no trial noise, half of
them at one who stands still and half at one who moves and punches, then by how far apart they stood: how
many land and where (the belly and the chest, below the belt, the head), the energy driven into each
(`pair_env.KICK_FULL_HIT`), how many push him below the belt at any time (`pair_env.FOUL`), how fast the
foot came and how high it touched, how soon after that both feet stand again, and who falls. Then the same
of all the kicks of whole fights, in which both step, punch and kick at random: a kick thrown while he still steps,
from too near, or as the other kicks too lands low far more often than one from his stance (2027-01-01). And how far
one press of a step carries him, back and in: practice with kicks took the step back from 31 cm to 15, and no count of
kicks or punches showed it (2027-01-01). With `--fighter` the AI named first is a learner for the kicks alone
(`ppo.py --kick-school`), and this one does the rest. About 20 seconds an AI.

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
# How long a step is watched after its key, in actions, as the engine's `print_ai_walk` does.
STEPPED = 45
# How many actions of the whole fights are watched (10 s), and what rooms their kicks are told by.
FIGHT = 300
FIGHT_ROOM = (0.45, 0.50, 0.55, 0.60, 0.70, 0.80)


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
            out["head"] = torch.maximum(out["head"], copies.s["k_headed"][:, 0].clamp(max=1).float())
    return {name: value.cpu().numpy() for name, value in out.items()}


@torch.no_grad()
def steps_of(copies, ai) -> str:
    """How far one press of a step carries each world's first fighter, his hips, at one who stands still: back in half
    of the worlds, in in the others, of which those count where there is room to go."""
    obs = copies.reset()
    copies.player[:] = pe.IDLE
    back = torch.arange(copies.W, device=copies.dev) % 2 == 0
    fell = torch.zeros(copies.W, device=copies.dev) > 0
    for t in range(SETTLE + STEPPED):
        if t == SETTLE:
            copies.walk_key[:, 0] = torch.where(back, pe.OUT_KEY, pe.IN_KEY)
            hips = copies.t_xpos[:, copies.hips_site, 0].clone()
            room = (hips[:, 1] - hips[:, 0]) / copies.H > 0.64
        obs, _pay, falls, *_rest = copies.step(engine_action(torch.tanh(ai(obs))))
        fell |= falls.reshape(copies.W, 2)[:, 0] > 0
    gone = (copies.t_xpos[:, copies.hips_site, 0] - hips)[:, 0] * 100.0
    told = []
    for name, rows, way in (("back", back & ~fell, -1.0), ("in", ~back & room & ~fell, 1.0)):
        far = (way * gone[rows]).cpu().numpy()
        told.append(f"{name} {np.median(far):.0f} cm (the shortest tenth {np.percentile(far, 10):.0f})")
    return f"one press of a step carries him {', '.join(told)}; he falls in {100.0 * float(fell.float().mean()):.1f}%"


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


@torch.no_grad()
def kicks_in_fights(copies, ai) -> list[str]:
    """What the kicks of whole fights do, both fighters' keys at random (`pair_env.RANDOM`), as `print_kicks_in_fights`
    plays them in the engine: all of them, then by how far apart the two stood as the key came."""
    at = {name: i for i, name in enumerate(pe.INFO_NAMES)}
    obs = copies.reset()
    edges = torch.tensor(FIGHT_ROOM, device=copies.dev)
    # For each fighter how far apart the two stood at its last kick's key, and what that kick has done so far; for each
    # room, what its kicks did. (A kick is over as the next key cuts it short, too, which the practice's info leaves out.)
    zero = torch.zeros(copies.n, device=copies.dev)
    apart_then, was_on, done = zero, zero > 0, torch.zeros((copies.n, 3), device=copies.dev)
    sums = {name: torch.zeros(len(FIGHT_ROOM) + 1, device=copies.dev) for name in ("kicks", "landed", "low", "joules", "fell")}
    for _ in range(FIGHT):
        copies.player[:] = pe.RANDOM
        obs, *_rest, info = copies.step(engine_action(torch.tanh(ai(obs))))
        begins, fell = info[:, at["kicked"]] > 0, info[:, at["kick_fell"]]
        on = copies.s["k_on"].reshape(-1) > 0
        now = torch.stack([copies.s["k_landed"].reshape(-1).float(), *copies.s["k_most"][..., :2].reshape(-1, 2).T], dim=1)
        over = was_on & (begins | ~on)
        landed, hit, low = torch.where(begins[:, None], done, now).T
        room = torch.bucketize(apart_then, edges)
        is_low = over & (landed > 0) & (low > hit)
        for name, value in (("kicks", over), ("landed", over & (landed > 0)), ("low", is_low), ("fell", fell),
                            ("joules", torch.where(over & (landed > 0) & ~is_low, hit, 0.0))):
            sums[name].index_add_(0, room, value.float())
        hips = copies.t_xpos[:, copies.hips_site, 0]
        apart_then = torch.where(begins, ((hips[:, 1] - hips[:, 0]) / copies.H).repeat_interleave(2), apart_then)
        was_on, done = on, now
    sums = {name: value.cpu().numpy() for name, value in sums.items()}

    def line(name, rows) -> str:
        kicks, landed, low, joules, fell = (float(sums[key][rows].sum()) for key in ("kicks", "landed", "low", "joules", "fell"))
        return (f"{name:22s} {kicks:5.0f} kicks, {100 * landed / max(kicks, 1):3.0f}% land, {100 * low / max(landed, 1):3.0f}% of those below the belt; "
                f"the others drive in {joules / max(landed - low, 1):3.0f} J; the kicker falls {100 * fell / max(kicks, 1):.1f}%")

    near = (0.0, *FIGHT_ROOM)
    far = (*FIGHT_ROOM, 9.0)
    return [line("in whole fights", slice(None))] + [line(f"  from {near[i]:.2f} to {far[i]:.2f}", slice(i, i + 1)) for i in range(len(near))]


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
        for line in kicks_in_fights(copies, ai):
            print(f"  {line}", flush=True)
        print(f"  {steps_of(copies, ai)}", flush=True)


if __name__ == "__main__":
    main()
