"""How near the fighters stand to each other in practice, what brings them
nearer, and what their punches do from each distance: thousands of tries played
on the GPU by a trained AI, in seconds.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\gaps.py RUN\\policy.pt [RUN2\\policy.pt ...]
        [--folder COPY] [--worlds 512] [--seconds 20] [--rises SHARE]

Made for the fighters standing pressed together (2026-12-21): in the game's
bouts the AI's fighters stood under 0.30 body heights apart, chests all but
touching, 42% of the time, where the hand-written ones never step nearer than
0.50 (`mover::NEAREST_STAND`) and nothing held the AI's to any distance.

It prints, for each AI, how much of their time two standing fighters are how far
apart (their hips, in body heights); how far a punch's and a step's key carries
the fighter's own hips toward the other, a while after the key with no other key
of its own come since; by how far apart they stood as its key came, how many
punches landed on the head, how fast, and how hard each turned it; and how fast
the arms tire besides (`pair_env.TIRING`). The engine's side of the same is the
game's bout trial (`RP_TRACE_BOUT`). Read-only.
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

# Under this the chests all but touch; the edges of the distances told apart, in
# body heights; and how long after a key its fighter's hips are looked at, in
# actions (a thirtieth of a second each).
PRESSED = 0.30
EDGES = (0.0, 0.30, 0.40, 0.50, 0.60, 9.0)
AFTER = (6, 15, 30, 45)


def record(policy: Path, folder: Path, worlds: int, seconds: float) -> dict:
    """What every fighter did on every action of `seconds` of play, as numpy
    arrays, an action a row: (action, world, fighter)."""
    from pair_gpu import PairGpu
    from test_pair_gpu import GpuPolicy

    copies = PairGpu(folder, worlds, 0, vary=True, pay="hard")
    act = GpuPolicy(policy, 1, 0.0)
    names = list(pe.INFO_NAMES)
    obs = copies.reset()
    kept = {name: [] for name in ("hips", "move", "age", "down", "punched", "landed", "speed", "turn", "over", "player", "tiring")}
    for _ in range(int(seconds * 30)):
        X = copies.t_xpos
        kept["hips"].append(copies._own_x(X, copies.pelvis_b).clone())
        kept["move"].append(copies.move.clone())
        kept["age"].append(copies.age.float().clone())
        kept["down"].append(copies.floored.clone())
        kept["player"].append(copies.player.clone())
        obs, _pay, fell, out, _final, info = copies.step(act(obs))
        info = info.view(worlds, 2, -1)
        for name, column in (("punched", "punched"), ("landed", "landed"), ("speed", "landing_speed"), ("turn", "head_turn"),
                             ("tiring", "tiring")):
            kept[name].append(info[..., names.index(column)].clone())
        kept["over"].append((fell | out).view(worlds, 2).any(1, keepdim=True).expand(-1, 2).clone())
    return {name: torch.stack(rows).cpu().numpy() for name, rows in kept.items()}


def told(name: str, r: dict) -> None:
    """The read-out of one AI's play `r` (`record`)."""
    hips, move, T = r["hips"], r["move"], len(r["hips"])
    # (Each fighter's hips are in its own frame, facing the other.)
    gap = np.repeat(-(hips[..., 0] + hips[..., 1])[..., None], 2, axis=-1)
    up = ~r["down"].any(-1)
    standing = gap[..., 0][up]
    minutes = r["down"].size / 1800.0
    shares = [f"{100 * np.mean((standing >= low) & (standing < high)):.0f}% {'under' if low == 0 else 'from'} "
              + (f"{high:.2f}" if low == 0 else f"{low:.2f}" + (f" to {high:.2f}" if high < 9 else " on"))
              for low, high in zip(EDGES, EDGES[1:])]
    print(f"{name}: {minutes:.0f} fighter-minutes; both standing, pressed together (hips under {PRESSED:.2f} body heights "
          f"apart) {100 * np.mean(standing < PRESSED):.1f}% of the time, {np.median(standing):.2f} apart at the middle")
    print("  how far apart: " + ", ".join(shares))
    # The two who come nearest: one who keeps punching, by what the other's player does.
    keeps = pe.MASHING if (r["player"] == pe.MASHING).any() else pe.PRESSING
    beside = []
    for other, name in ((pe.IDLE, "stands still"), (pe.PACED, "is played at a person's pace"), (keeps, "does the same")):
        two = ((r["player"] == keeps) & (r["player"][..., ::-1] == other)).any(-1) & up
        if two.sum() > 1000:
            beside.append(f"{100 * np.mean(gap[..., 0][two] < PRESSED):.1f}%, {np.median(gap[..., 0][two]):.2f} apart, where the other {name}")
    print(f"  pressed together with a player who keeps {'mashing the punches' if keeps == pe.MASHING else 'pressing in'}: "
          + "; ".join(beside))
    # A key's action: a punch's by its flag, a step's as its move begins (its clock at 0).
    walks = (move == fe.ADVANCE) | (move == fe.RETREAT)
    walked = np.zeros_like(walks)
    walked[1:] = walks[1:] & (r["age"][1:] < r["age"][:-1] + 1e-6) & ~r["over"][:-1]
    walked[1:] |= walks[1:] & (move[1:] != move[:-1]) & ~r["over"][:-1]
    punched = r["punched"] > 0
    any_key = punched | walked
    # How long until the fighter's next key, the try's end, or either going down.
    stop = r["over"] | r["down"].any(-1, keepdims=True)
    free = np.zeros(any_key.shape, dtype=np.int32)
    left = np.zeros(any_key.shape[1:], dtype=np.int32)
    for t in range(T - 1, -1, -1):
        free[t] = left
        left = np.where(any_key[t] | stop[t], 0, left + 1)
    height = 175.0  # body heights to centimetres
    # (`punched` is told of the action whose end began the punch: its move is the next action's.)
    kinds = [("a jab", punched & (np.roll(move, -1, 0) == fe.JAB)), ("a cross", punched & (np.roll(move, -1, 0) == fe.CROSS)),
             ("a step in", walked & (move == fe.ADVANCE)), ("a step back", walked & (move == fe.RETREAT))]
    print("  how far its own key carries a fighter toward the other, with no other key of its own since (cm at the middle):")
    for kind, begins in kinds:
        cells = []
        for n in AFTER:
            t, w, k = np.nonzero(begins[: T - n] & (free[: T - n] >= n))
            went = (hips[t + n, w, k] - hips[t, w, k]) * height
            cells.append(f"{np.median(went):+.0f} after {n / 30:.1f} s" if len(went) > 20 else "too few")
        t, w, k = np.nonzero(begins[: T - 30] & (free[: T - 30] >= 30))
        near = []
        for low, high in zip(EDGES, EDGES[1:]):
            inside = (gap[t, w, k] >= low) & (gap[t, w, k] < high)
            if inside.sum() > 20:
                went = (hips[t + 30, w, k] - hips[t, w, k])[inside] * height
                near.append(f"{'under ' + format(high, '.2f') if low == 0 else 'from ' + format(low, '.2f')}: {np.median(went):+.0f}")
        print(f"    {kind}: {', '.join(cells)}; after 1 s by how far apart they stood: {', '.join(near)}")
    print("  punches by how far apart they stood as the key came (thrown, landed on the head, at what speed, the head turned by each):")
    # Each landing goes to its fighter's last punch key.
    last_key = np.full(hips.shape[1:], -1)
    key_gap, landings = [], []
    for t in range(T):
        w, k = np.nonzero(r["landed"][t] > 0)
        begun = last_key[w, k]
        fine = begun >= 0
        landings.append(np.stack([gap[begun[fine], w[fine], k[fine]], r["speed"][t, w, k][fine], r["turn"][t, w, k][fine]], 1))
        w, k = np.nonzero(punched[t])
        key_gap.append(gap[t, w, k])
        last_key[punched[t]] = t
    key_gap, landings = np.concatenate(key_gap), np.concatenate(landings)
    for low, high in zip(EDGES, EDGES[1:]):
        thrown = int(((key_gap >= low) & (key_gap < high)).sum())
        mine = landings[(landings[:, 0] >= low) & (landings[:, 0] < high)]
        if thrown > 20:
            name = f"under {high:.2f}" if low == 0 else (f"{low:.2f} to {high:.2f}" if high < 9 else f"{low:.2f} on")
            print(f"    {name:<13} {thrown:6d} thrown, {100 * len(mine) / thrown:3.0f}% landed"
                  + (f", {mine[:, 1].mean():.2f} m/s, {mine[:, 2].mean():5.1f} rad/s each" if len(mine) else ""))
    print(f"  all: {len(key_gap) / minutes:.0f} punches a fighter-minute, {100 * len(landings) / max(len(key_gap), 1):.0f}% landed on "
          f"the head at {landings[:, 1].mean():.2f} m/s, {landings[:, 2].mean():.1f} rad/s each, {landings[:, 2].sum() / minutes:.0f} "
          f"rad/s a fighter-minute, {100 * np.mean(landings[:, 2] >= pe.KNOCKOUT_TURN / 2):.0f}% past half a knockout")
    # (`tiring` is a rate, a second; an action is a thirtieth of one.)
    waste = r["tiring"][~r["down"]].sum() / 30.0
    print(f"  the arms tire {waste / minutes:.1f} a fighter-minute besides the punches' own first {pe.PUNCH_TIRES_FREE:.1f} s, "
          f"{waste / max(len(key_gap), 1):.3f} a punch (a muscle's whole strength 1)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--folder", type=Path, default=None, help="the copy they practise on (default: each one's own)")
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--seconds", type=float, default=20.0, help="seconds of play in each world")
    parser.add_argument("--rises", type=float, metavar="SHARE", help="as `ppo.py --rises`, for an AI that gets up by itself")
    parser.add_argument("--muscle-time", type=float, nargs=3, metavar=("BUILT", "LOW", "HIGH"), help="as `ppo.py --muscle-time`")
    parser.add_argument("--tired-arms", type=float, default=1.0, help="as `ppo.py --tired-arms`, how weak an arm may begin")
    parser.add_argument("--punch-creep", type=float, default=0.0, help="as `ppo.py --punch-creep`")
    parser.add_argument("--mashers", action="store_true", help="as `ppo.py --mashers`, players among them who mash the punches")
    parser.add_argument("--places", action="store_true", help="show the AIs their places even where their files do not say they learned with them")
    args = parser.parse_args()
    if args.muscle_time:
        fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = args.muscle_time[0], tuple(args.muscle_time[1:])
    if args.rises is not None:
        pe.RISES, pe.START_DOWN = True, args.rises
    pe.TIRED_ARMS, pe.PUNCH_CREEP = args.tired_arms, args.punch_creep
    if args.mashers:
        pe.PLAYERS = pe.PLAYERS_MASHING
    for policy in args.policies:
        saved = torch.load(policy, map_location="cpu", weights_only=False)
        folder = args.folder or Path(saved["model_folder"])
        pe.practise_as(saved, args.places)
        told(policy.parent.name, record(policy, folder, args.worlds, args.seconds))


if __name__ == "__main__":
    main()
