"""Finds a push kick for the fighter's own body, to be shown to the AI once (`lay_moves.py --kicks`),
as `step_search.py` found its step and `punch_search.py` its punches: no recording of a person.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\kick_search.py --init RUN\\policy.pt --folder COPY
        --out KICK.json [--start KICK0.json] [--minutes 2] [--check] [--film-like]

The kick is a script of `NAMES`: the knee lifted, the leg pushed out, drawn in and set down, how long
each takes, and what the standing leg, the back and the trunk's turn do meanwhile, laid over the AI's
own answers (`Kicks`): it keeps the balance with all that the script leaves it, and has its body back
as the foot comes down. Hundreds of kicks are tried at once in the practice itself (`pair_gpu.PairGpu`
with `pair_env.KICKS`), each on `--each` varied bodies from `SPACINGS` body heights, at a fighter who stands or
fights back, and scored by what practice pays: the push, the leg's going out, and a fall's price. CMA-ES
(Hansen's `cma`) moves on to the next ones.

`--check` plays the kick of `--start` alone, and prints by distance how often it lands, how hard it pushes
and who falls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402
from ppo import AGE_SEEN, OUTS, TRUNK_OUTS, engine_action  # noqa: E402

# How far apart the hips stand as a kick is tried, in body heights.
SPACINGS = (0.50, 0.55, 0.60, 0.65, 0.70)
# How long the fighters stand before the key and how long a kick is watched, in actions.
SETTLE, WATCH = 12, 66
# A fall's price beside practice's pay, as `ppo.py --fall-cost`.
FALL_COST = 300.0
KICKS_WITH, STANDS_ON = fe.LEG_PLACES[:3], fe.LEG_PLACES[3:]
# The script's numbers, each with the least and the most it may be: seconds, then radians from the
# stance (none: the joint's own range), then shares of the trunk's turn.
NAMES = {
    "t_lift": (0.08, 0.35), "t_push": (0.06, 0.30), "t_back": (0.05, 0.30), "t_down": (0.0, 0.40),
    "lift_hip": (0.0, None), "lift_knee": (None, 0.3), "lift_ankle": (None, None),
    "push_hip": (0.0, None), "push_knee": (-0.8, None), "push_ankle": (None, None),
    "lift_sup_hip": (-0.6, 0.6), "lift_sup_knee": (-0.6, 0.6), "lift_sup_ankle": (-0.5, 0.5),
    "push_sup_hip": (-0.6, 0.6), "push_sup_knee": (-0.6, 0.6), "push_sup_ankle": (-0.5, 0.5),
    "lift_low": (-0.5, 0.5), "push_low": (-0.5, 0.5), "mid": (-0.3, 0.16), "pelvis": (-1.0, 1.0), "chest": (-1.0, 1.0),
}


def bounds(ranges: np.ndarray) -> np.ndarray:
    """The least and the most of each of `NAMES`, a joint's own range where it has none."""
    joint = {"hip": KICKS_WITH[0], "knee": KICKS_WITH[1], "ankle": KICKS_WITH[2]}
    out = []
    for name, (low, high) in NAMES.items():
        own = ranges[joint[name.split("_")[-1]]] if None in (low, high) else (0.0, 0.0)
        out.append((own[0] if low is None else low, own[1] if high is None else high))
    return np.array(out)


def table_of(scripts: np.ndarray, ranges: np.ndarray, actions: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """What each script ((kicks, `NAMES`)) aims at in each of a kick's first `actions` actions, as the AI's
    outputs after its tanh ((kicks, actions, `OUTS`)), and for what share of the action it does so."""
    n = len(scripts)
    of = {name: scripts[:, i] for i, name in enumerate(NAMES)}
    ends = np.cumsum([of["t_lift"], of["t_push"], of["t_back"], of["t_down"]], axis=0)
    value, share = np.zeros((n, actions, OUTS)), np.zeros((n, actions, OUTS))
    along = lambda joint, turn: 2.0 * (turn - ranges[joint][0]) / (ranges[joint][1] - ranges[joint][0]) - 1.0  # noqa: E731
    parts = 8
    for i in range(actions):
        for part in range(parts):
            t = (i + (part + 0.5) / parts) * fe.ACTION_SECONDS
            pushes, over = (t >= ends[0]) & (t < ends[1]), t >= ends[2]
            for kind, on in (("lift", ~pushes & ~over), ("push", pushes)):
                aims = {KICKS_WITH[0]: "hip", KICKS_WITH[1]: "knee", KICKS_WITH[2]: "ankle",
                        STANDS_ON[0]: "sup_hip", STANDS_ON[1]: "sup_knee", STANDS_ON[2]: "sup_ankle",
                        fe.TRUNK_PLACES[0]: "low"}
                for joint, name in aims.items():
                    value[:, i, joint] += on * along(joint, of[f"{kind}_{name}"])
                    share[:, i, joint] += on
            on = ~over
            value[:, i, fe.TRUNK_PLACES[1]] += on * along(fe.TRUNK_PLACES[1], of["mid"])
            share[:, i, fe.TRUNK_PLACES[1]] += on
            for place, name in zip(TRUNK_OUTS, ("pelvis", "chest")):
                value[:, i, place] += on * of[name]
                share[:, i, place] += on
            # Set down: the kicking leg back to the stance, the rest the AI's own.
            down = over & (t < ends[3])
            for joint in KICKS_WITH:
                value[:, i, joint] += down * along(joint, 0.0)
                share[:, i, joint] += down
    value = np.divide(value, share, out=np.zeros_like(value), where=share > 0.0)
    return np.clip(value, -1.0, 1.0), share / parts


class Kicks:
    """Scripted kicks laid over an AI's answers (before the tanh) for the fighters that kick now
    (`lay_moves.py`): one for all, or with `which`, each fighter's own of several."""

    def __init__(self, scripts, copies, which: torch.Tensor | None = None):
        scripts = np.atleast_2d(np.asarray(scripts, dtype=float))
        value, share = table_of(scripts, copies.ranges.cpu().numpy())
        self.value, self.share = (torch.as_tensor(x, dtype=torch.float32, device=copies.dev) for x in (value, share))
        self.which = which

    @staticmethod
    def read(path: Path, copies) -> "Kicks":
        found = json.loads(Path(path).read_text(encoding="utf-8"))
        return Kicks([found[name] for name in NAMES], copies)

    @staticmethod
    def told(obs: torch.Tensor) -> torch.Tensor:
        """What an AI that knows no kick is shown in one's place: told to stand, as it has long since."""
        kicks = (obs[:, fe.KICK] > 0.5)[:, None]
        standing = obs.clone()
        standing[:, fe.KICK] = 0.0
        standing[:, fe.MOVE + fe.STAND] = 1.0
        standing[:, AGE_SEEN] = 1.0
        return torch.where(kicks, standing, obs)

    def over(self, obs: torch.Tensor, answers: torch.Tensor, copies) -> torch.Tensor:
        """`answers` with the script over those of the fighters that kick."""
        kicks = obs[:, fe.KICK] > 0.5
        at = torch.round(obs[:, AGE_SEEN] * fe.MOVE_AGE_MOST / fe.ACTION_SECONDS).long()
        kicks = kicks & (at < self.value.shape[1])
        at = at.clamp(max=self.value.shape[1] - 1)
        which = self.which if self.which is not None else torch.zeros_like(at)
        value, share = self.value[which, at], self.share[which, at] * kicks[:, None]
        mixed = share * value + (1.0 - share) * torch.tanh(answers)
        return torch.where(share > 0.0, torch.atanh(mixed.clamp(-0.985, 0.985)), answers)


class Tries:
    """Kicks tried in the practice: `play` gives each world's what practice pays and what came of it."""

    def __init__(self, init: Path, folder: Path, worlds: int, seed: int = 0, vary: bool = True, spacings=SPACINGS):
        from lay_moves import practise_kicks
        from pair_gpu import PairGpu
        from ppo import Player

        practise_kicks()
        pe.START_SPACINGS = tuple(spacings)
        self.copies = PairGpu(folder, worlds, seed, vary=vary, pay="hard")
        self.base = Player(torch.load(init, map_location="cpu", weights_only=False)).to(self.copies.dev)
        self.W = worlds
        self.ranges = self.copies.ranges.cpu().numpy()
        names = list(pe.INFO_NAMES)
        self.at = {name: names.index(name) for name in names}

    @torch.no_grad()
    def play(self, scripts: np.ndarray, which: np.ndarray | None = None, ai=None) -> dict[str, np.ndarray]:
        """Each world's first fighter kicks once with `scripts[which[world]]` (or, `ai`, as that AI does by
        itself) at the other, who stands still in every second world and does as its player says in the
        rest."""
        c, W = self.copies, self.W
        obs = c.reset()
        c.player[:, 0] = pe.IDLE
        c.player[::2, 1] = pe.IDLE
        rows = None if which is None else torch.as_tensor(which, device=c.dev).long().repeat_interleave(2)
        script = None if ai is not None else Kicks(scripts, c, rows)
        X = c.t_xpos
        apart = lambda: (X[:, c.hips_site[1], 0] - X[:, c.hips_site[0], 0]) / c.H  # noqa: E731
        zero = lambda: torch.zeros(W, device=c.dev)  # noqa: E731
        out = {name: zero() for name in ("pay", "fell", "landed", "push", "speed", "up", "out", "felled", "low")}
        out["low"] += 9.0
        lives = torch.ones(W, dtype=torch.bool, device=c.dev)
        for t in range(SETTLE + 1 + WATCH):
            if t == SETTLE:
                c.punch_key[:, 0] = pe.KICK_KEY
                out["from"], out["his"] = apart().clone(), X[:, c.hips_site[1], 0].clone()
            if ai is not None:
                answers = ai(obs)
            else:
                answers = script.over(obs, self.base(Kicks.told(obs)), c)
            obs, pay, fell, over, _final, info = c.step(engine_action(torch.tanh(answers)))
            if t <= SETTLE:
                continue
            info = info.reshape(W, 2, -1)
            read = lambda name, who=0: info[:, who, self.at[name]] * lives  # noqa: E731
            out["pay"] += pay.reshape(W, 2)[:, 0] * lives
            went = fell.reshape(W, 2)[:, 0].float() * lives
            out["fell"] += went
            for name, told in (("landed", "kick_landed"), ("push", "kick_push"), ("speed", "kick_speed"), ("up", "kick_up")):
                out[name] += read(told)
            out["out"] = torch.maximum(out["out"], c.k_out[:, 0] * lives)
            out["felled"] += read("kick_felled", 1)
            hips = X[:, c.hips_site[0], 2] / c.H
            out["low"] = torch.where(lives, torch.minimum(out["low"], hips), out["low"])
            if t == SETTLE + 1 + 24:
                out["away"] = X[:, c.hips_site[1], 0].clone() - out["his"]
            # (A world whose try ended, or began again, tells nothing more of this kick.)
            lives &= ~(went > 0.0) & ~over.reshape(W, 2).any(dim=1)
        return {name: value.cpu().numpy() for name, value in out.items()}


def worth(got: dict[str, np.ndarray]) -> np.ndarray:
    """What a try is worth: practice's pay, a fall's price, and hips that do not sink into a squat."""
    return got["pay"] - FALL_COST * got["fell"] - 400.0 * np.maximum(0.44 - got["low"], 0.0)


def said(got: dict[str, np.ndarray], rows) -> str:
    landed = got["landed"][rows] > 0
    mean = lambda name: float(got[name][rows][landed].mean()) if landed.any() else math.nan  # noqa: E731
    return (f"lands {landed.mean():4.0%}, push {mean('push'):4.0f} N s, the foot at {mean('speed'):4.1f} m/s and {mean('up'):.2f} up, "
            f"him {100 * mean('away'):+4.0f} cm; the kicker falls {got['fell'][rows].mean():4.0%}, he falls {got['felled'][rows].mean():4.0%}; "
            f"the leg out {got['out'][rows].mean():.2f}, worth {worth(got)[rows].mean():+5.0f}")


def by_distance(got: dict[str, np.ndarray], spacings) -> list[str]:
    near = np.abs(got["from"][:, None] - np.array(spacings)[None]).argmin(axis=1)
    return [f"  from {gap:.2f} ({int((near == i).sum()):4d}): {said(got, near == i)}" for i, gap in enumerate(spacings) if (near == i).any()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True, help="the AI that keeps the balance (a policy.pt)")
    parser.add_argument("--folder", type=Path, required=True, help="the copy (build_model.py), with a kick's bits")
    parser.add_argument("--start", type=Path, help="a kick to begin from")
    parser.add_argument("--out", type=Path, help="where the best kick goes")
    parser.add_argument("--minutes", type=float, default=2.0)
    parser.add_argument("--worlds", type=int, default=2048)
    parser.add_argument("--each", type=int, default=32, help="bodies each kick is tried on")
    parser.add_argument("--spread", type=float, default=0.12, help="how far the first tries go, as a share of each number's range")
    parser.add_argument("--check", action="store_true", help="play the kick of --start alone and say what comes of it")
    parser.add_argument("--ai", action="store_true", help="with --check: the AI kicks by itself, with no script")
    parser.add_argument("--spacings", type=float, nargs="*", default=list(SPACINGS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tries = Tries(args.init, args.folder, args.worlds, args.seed, spacings=args.spacings)
    limits = bounds(tries.ranges)
    low, wide = limits[:, 0], limits[:, 1] - limits[:, 0]
    start = np.array([0.5] * len(NAMES)) * wide + low
    if args.start:
        found = json.loads(args.start.read_text(encoding="utf-8"))
        found = found.get("lead", found)
        start = np.array([found[name] for name in NAMES])
    if args.check:
        got = tries.play(start[None], np.zeros(args.worlds, dtype=int), ai=tries.base if args.ai else None)
        print(f"{args.worlds} kicks: {said(got, slice(None))}")
        print("\n".join(by_distance(got, args.spacings)))
        still = np.arange(args.worlds) % 2 == 0
        print(f"  at one who stands still: {said(got, still)}\n  at one who fights:       {said(got, ~still)}")
        return
    import cma

    many = args.worlds // args.each
    es = cma.CMAEvolutionStrategy(np.clip((start - low) / wide, 0.02, 0.98), args.spread,
                                  {"bounds": [0.0, 1.0], "seed": args.seed + 1, "verbose": -9, "popsize": many})
    which = np.tile(np.arange(many), args.each)
    began, rounds = time.perf_counter(), 0
    while (gone := (time.perf_counter() - began) / 60.0) < args.minutes:
        xs = np.array(es.ask())
        got = tries.play(xs * wide + low, which)
        value = worth(got).reshape(args.each, many).mean(axis=0)
        es.tell(list(xs), list(-value))
        rounds += 1
        if rounds % 8 == 1:
            best = which == int(value.argmax())
            print(f"{gone:4.1f} min, {rounds * many:,} kicks: worth {value.mean():+5.0f} on average, the best {value.max():+5.0f}: {said(got, best)}", flush=True)
    # The middle of where the search went: the best single one had luck too.
    script = np.clip(es.result.xfavorite, 0.0, 1.0) * wide + low
    got = tries.play(script[None], np.zeros(args.worlds, dtype=int))
    print(f"the kick found, {args.worlds} times: {said(got, slice(None))}")
    print("\n".join(by_distance(got, args.spacings)))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({name: round(float(v), 4) for name, v in zip(NAMES, script)}, indent=1) + "\n", encoding="utf-8")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
