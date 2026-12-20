"""Whether the fighters stand on their own feet or lean on each other in
practice, and which of their falls come of it: thousands of tries played on
the GPU by a trained AI, in seconds.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\leaning.py RUN\\policy.pt [RUN2\\policy.pt ...]
        [--folder COPY] [--worlds 1024] [--seconds 40] [--engine-fights] [--noise 0.0]

The engine's read-out of the same is `print_leaning` (`src/simulation/
ai_fighters/tests/leaning.rs`), with the same measures: a body at rest whose
centre of mass is past its feet is held up by something else, and past the
ball of its front-most foot on the floor by 5 cm it leans forward, on the
other fighter. Built on what the films of the falls showed (2026-12-20): the
fighter that falls first lies against the other like a plank against a wall,
its feet far behind it, until the other gives way.

It prints, for each AI, how much of their time the fighters lean, for how
long at a stretch and how hard the other holds them, the falls a
fighter-minute by what the fighter was doing and how it stood in the second
before, and how near the two stood. As built it plays practice as it is
(`ppo.py`'s: the bodies varied, its players, its starts); `--engine-fights`
plays the engine's test fights' instead (random keys for both, 0.78 body
heights apart, the bodies as built), each to its first fall. `--rows FILE`
also writes every action of every world's first try as the engine's table
(`RP_LEANING`, its `HEADER`: the world as the fight, a step of the engine's
clock every other one, the pushes left at 0), so that one analysis reads
both. Read-only but for that file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402

# How far past its front-most foot's ball (behind its rear-most foot's heel) a
# centre of mass must be to lean, how near the floor a foot's lower end stands
# on it (`leaning.rs`), both in metres, and the second before a fall looked at,
# in actions, less the last tenth of it, in which the fighter falls already.
PAST, ON_FLOOR = 0.05, 0.03
BEFORE, FALLING = 30, 3
MOVES = ("standing", "stepping in", "stepping back", "the jab", "the cross")


class Balance:
    """Where each fighter's centre of mass is over its feet, for every world."""

    def __init__(self, copies):
        self.c = copies
        sides, m, dev = copies.ref.sides, copies.ref.model, copies.dev
        soles = np.array([[[m.geom(f"{s.f.prefix}sole{foot}_{at}").id for at in (0, 1)]
                           for foot in s.f.meta["rig"]["feet"]] for s in sides])
        self.soles = torch.as_tensor(soles, device=dev)  # (fighter, foot, heel and ball)
        self.radius = torch.as_tensor(m.geom_size[soles, 0], dtype=torch.float32, device=dev)
        self.at = wp.to_torch(copies.d.geom_xpos)
        self.facing = copies.facing.view(1, 2, 1, 1)

    def read(self) -> dict:
        c, H = self.c, self.c.H
        ends = self.at[:, self.soles]  # (world, fighter, foot, end, xyz)
        x = ends[..., 0] * self.facing
        off = (ends[..., 2] - self.radius).amin(-1)
        down = off < ON_FLOOR
        com = c._body_x() * H
        front = torch.where(down, x[..., 1], -torch.inf).amax(-1)
        back = torch.where(down, x[..., 0], torch.inf).amin(-1)
        standing = down.any(-1)
        X = c.t_xpos
        hips = c._own_x(X, c.pelvis_b) * H
        low, top = X[:, c.thorax_a], X[:, c.thorax_b]
        chest = torch.atan2((top[..., 0] - low[..., 0]) * c.facing, top[..., 2] - low[..., 2])
        self.table = (com, x, off, hips, low, top, X)
        return {
            "past": torch.where(standing, com - front, torch.zeros_like(com)),
            "behind": torch.where(standing, back - com, torch.zeros_like(com)),
            "chest": torch.rad2deg(chest),
            "hips_z": X[:, c.pelvis_b, 2] / H,
            "one_leg": (down.sum(-1) == 1),
            "apart": (-(hips[:, 1] + hips[:, 0]) / H)[:, None].expand(-1, 2),
        }


    def rows(self, move: torch.Tensor) -> torch.Tensor:
        """The engine's table's columns past the fight, the step and the
        fighter (`HEADER`), from what `read` read last: (world, fighter, 20)."""
        c = self.c
        com, x, off, hips, low, top, X = self.table
        mass = c.t_mass[:, c.bodies]
        com_z = (mass * c.t_xipos[:, c.bodies, 2]).sum(-1) / mass.sum(-1)
        chest = torch.atan2((top[..., 0] - low[..., 0]) * c.facing, top[..., 2] - low[..., 2])
        a, b = X[:, c.pelvis_a], X[:, c.pelvis_b]
        pelvis = torch.atan2((a[..., 0] - b[..., 0]) * c.facing, a[..., 2] - b[..., 2])
        cm = torch.stack([com, com_z, hips, b[..., 2], x[:, :, 0, 0], x[:, :, 0, 1], x[:, :, 1, 0], x[:, :, 1, 1],
                          off[..., 0], off[..., 1]], -1) * 100.0
        return torch.cat([torch.ones_like(cm[..., :1]), move[..., None].float(), cm, torch.rad2deg(chest)[..., None],
                          torch.rad2deg(pelvis)[..., None], torch.zeros_like(cm[..., :6])], -1)


HEADER = ("seed,step,body,up,move,com_x,com_y,hips_x,hips_y,lead_heel,lead_ball,rear_heel,rear_ball,lead_off,rear_off,"
          "chest,pelvis,push_x,push_y,lead_up,rear_up,lead_x,rear_x")


def census(policy: Path, folder: Path, worlds: int, seconds: float, noise: float, engine_fights: bool,
           rows_to: Path | None = None) -> None:
    from pair_gpu import PairGpu
    from test_pair_gpu import GpuPolicy

    if engine_fights:
        pe.PLAYERS = np.array([pe.RANDOM])
        pe.START_SPACINGS = (0.78,)
    copies = PairGpu(folder, worlds, 0, vary=not engine_fights, pay="hard")
    act = GpuPolicy(policy, 1, noise)
    balance = Balance(copies)
    obs = copies.reset()
    dev, W = copies.dev, worlds
    names = ("past", "behind", "chest", "hips_z", "one_leg", "apart")
    ring = torch.zeros((BEFORE, len(names), W, 2), device=dev)
    moves = torch.zeros((BEFORE, W, 2), dtype=torch.long, device=dev)
    age = torch.zeros(W, dtype=torch.long, device=dev)  # actions into each try
    leaning = torch.zeros((W, 2), dtype=torch.long, device=dev)  # how long each has leaned on
    time = torch.zeros((), device=dev)
    lean_time, back_time, one_leg_time = (torch.zeros((), device=dev) for _ in range(3))
    by_move = torch.zeros(5, device=dev)
    lean_by_move = torch.zeros(5, device=dev)
    stretches, falls, ended = [], [], torch.zeros(3, device=dev)
    # The table: each world's first try, to its end.
    table, first = [], torch.ones(W, dtype=torch.bool, device=dev)
    for k in range(int(seconds * 30)):
        now = balance.read()
        move = copies.move.clone()
        if rows_to is not None and first.any():
            world = torch.nonzero(first)[:, 0]
            at = torch.stack([world, torch.full_like(world, 2 * k)], -1)[:, None].expand(-1, 2, -1).float()
            body = torch.arange(2, device=dev).view(1, 2, 1).expand(len(world), -1, -1).float()
            table.append(torch.cat([at, body, balance.rows(move)[world]], -1).view(-1, 23).cpu())
        ring = torch.roll(ring, -1, 0)
        moves = torch.roll(moves, -1, 0)
        ring[-1] = torch.stack([now[name].float() for name in names])
        moves[-1] = move
        lean = now["past"] >= PAST
        time += 2 * W
        lean_time += lean.sum()
        back_time += (now["behind"] >= PAST).sum()
        one_leg_time += now["one_leg"].sum()
        by_move += torch.bincount(move.flatten(), minlength=5)
        lean_by_move += torch.bincount(move[lean], minlength=5)
        over = (leaning > 0) & ~lean
        if over.any():
            stretches.append(leaning[over].cpu())
        leaning = torch.where(lean, leaning + 1, 0)
        players = copies.player.clone()
        obs, _pay, fell, out, _final, _info = copies.step(act(obs))
        fell, out = fell.view(W, 2), out.view(W, 2)
        age += 1
        knocked = out.all(1) & (age < int(fe.TRY_SECONDS / fe.ACTION_SECONDS))
        ended += torch.stack([fell.any(1).sum(), knocked.sum(), (out.all(1) & ~knocked).sum()])
        if fell.any():
            world, body = torch.nonzero(fell, as_tuple=True)
            seen = ring[:, :, world, body].permute(2, 0, 1).cpu().numpy()  # (fall, action, measure)
            left = ring[:, :, world, 1 - body].permute(2, 0, 1).cpu().numpy()
            falls.append((seen, moves[:, world, body].T.cpu().numpy(), left,
                          players[world, 1 - body].cpu().numpy(), age[world].cpu().numpy(),
                          fell[world].all(1).cpu().numpy()))
        done = (fell | out).any(1)
        if rows_to is not None and (done & first).any():
            # The fall itself: the fighter that fell, down.
            world = torch.nonzero(done & first & fell.any(1))[:, 0]
            if len(world):
                last = torch.zeros((len(world), 2, 23))
                last[..., 0], last[..., 1] = world.cpu()[:, None].float(), 2 * k + 2
                last[:, 1, 2] = 1
                last[..., 3] = (~fell[world]).float().cpu()
                last[..., 13:15] = 99.0  # no foot's place read
                table.append(last.view(-1, 23))
        first &= ~done
        age = torch.where(done, 0, age)
        leaning = torch.where(done[:, None], 0, leaning)
    if rows_to is not None:
        np.savetxt(rows_to, torch.cat(table).numpy(), delimiter=",", header=HEADER, comments="", fmt="%.6g")
        print(f"wrote every action of each world's first try to {rows_to}")
    minutes = float(time) / 30.0 / 60.0
    print(f"{policy.parent.name}: {minutes:.0f} fighter-minutes; tries ended by a fall {int(ended[0])}, a knockout "
          f"{int(ended[1])}, the time {int(ended[2])}")
    long = torch.cat(stretches).numpy() / 30.0 if stretches else np.zeros(0)
    print(f"  leaning forward past its feet (5+ cm): {100 * float(lean_time / time):.1f}% of the time, "
          f"{len(long) / minutes:.1f} stretches a fighter-minute, {np.median(long) if len(long) else 0:.2f} s at the "
          f"middle, {(long >= 1.0).sum() / minutes:.2f} a fighter-minute of 1 s or longer; "
          f"back behind them {100 * float(back_time / time):.1f}%; on one foot {100 * float(one_leg_time / time):.1f}%")
    share = (lean_by_move / by_move.clamp(min=1)).cpu().numpy()
    print("  leaning by move: " + ", ".join(f"{name} {100 * s:.1f}%" for name, s in zip(MOVES, share)))
    if not falls:
        print("  no falls")
        return
    seen = np.concatenate([f[0] for f in falls])
    moved = np.concatenate([f[1] for f in falls])
    other = np.concatenate([f[3] for f in falls])
    into = np.concatenate([f[4] for f in falls])
    both = np.concatenate([f[5] for f in falls])
    kept = into >= BEFORE  # with a whole second of its try before it
    before = seen[:, : BEFORE - FALLING]
    leaned = (before[..., 0] >= PAST).mean(1) >= 0.5
    back = (before[..., 1] >= PAST).mean(1) >= 0.5
    forward = seen[:, -1, 2] > 0
    print(f"  {len(seen)} falls, {len(seen) / minutes:.2f} a fighter-minute, {100 * forward.mean():.0f}% forward, "
          f"{int(both.sum() // 2)} tries in which both fell at once, {(~kept).sum()} within the try's first second")
    for name, which in (("leaning forward past its feet for half of the second before or more", leaned),
                        ("leaning back behind them as long", back & ~leaned), ("neither", ~leaned & ~back)):
        print(f"  falls {name}: {which[kept].sum()} ({100 * which[kept].mean():.0f}%)")
    last = moved[:, -1 - FALLING]
    print("  by move: " + ", ".join(
        f"{name} {(last == k).sum()} ({(last == k).sum() / max(float(by_move[k]) / 1800.0, 1e-9):.2f} a minute of it)"
        for k, name in enumerate(MOVES)))
    print("  by the other's player: " + ", ".join(
        f"{name} {(other == k).sum()}" for k, name in enumerate(("random keys", "pressing in", "a person's pace", "no key"))))
    # The fighter left standing as the other fell: would it have stood?
    left = np.concatenate([f[2] for f in falls])[~both]
    at = left[:, -1, 0]
    print(f"  the fighter left standing as the other fell: its centre of mass 5+ cm past its front foot in "
          f"{100 * (at >= PAST).mean():.0f}%, 20+ cm in {100 * (at >= 0.2).mean():.0f}%, 40+ cm in "
          f"{100 * (at >= 0.4).mean():.0f}% ({100 * np.median(at):+.0f} cm at the middle)")
    half = seen[kept, BEFORE // 2]
    print(f"  half a second before: its centre of mass {100 * np.median(half[:, 0]):+.0f} cm past its front foot at the "
          f"middle, its chest {np.median(half[:, 2]):+.0f} degrees, the hips {np.median(half[:, 5]):.2f} body heights apart")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--folder", type=Path, default=None, help="the copy they practise on (default: each one's own)")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=40.0, help="seconds of play in each world")
    parser.add_argument("--noise", type=float, default=0.0, help="the trial noise the AI acts with (before the tanh)")
    parser.add_argument("--engine-fights", action="store_true",
                        help="the engine's test fights' keys, start and bodies, not practice's")
    parser.add_argument("--rows", type=Path, default=None, help="write the engine's table of every action here (one AI)")
    parser.add_argument("--muscle-time", type=float, nargs=3, metavar=("BUILT", "LOW", "HIGH"),
                        help="as `ppo.py --muscle-time`")
    args = parser.parse_args()
    if args.muscle_time:
        fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = args.muscle_time[0], tuple(args.muscle_time[1:])
    for policy in args.policies:
        folder = args.folder or Path(torch.load(policy, map_location="cpu", weights_only=False)["model_folder"])
        census(policy, folder, args.worlds, args.seconds, args.noise, args.engine_fights, args.rows)


if __name__ == "__main__":
    main()
