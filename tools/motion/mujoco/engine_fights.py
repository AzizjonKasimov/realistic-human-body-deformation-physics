"""The engine's random test fights, played in the MuJoCo copy: the same keys
on the same steps, from the same start, by the same AI, so that how often
the copy's fighters fall can be set beside how often the engine's do.

The engine's read-outs (`print_ai_fight_punches`, `print_ai_falls`, the
quick check's 40 fights) press `side_fights::RandomMoves`'s keys: for each
fighter on each step of the engine (1/60 s), a key at one chance in 15, two
in five of them a jab, two a cross, one a step in, one a step out, and the
rest a hold the AI's fighters do nothing with, from fighters standing
`SIDE_FIGHTER_SPACING` (0.78) body heights apart. Practice draws the same
random keys for two players in seven, but also presses in, keys at a
person's pace or none, starts from 0.45 to 0.78 apart and varies the body
each try (`pair_env`). Here every fight has the engine's keys
(`RandomMoves` rebuilt bit for bit), the engine's start and the body as
built (`PairPractice(vary=False)`), its AI acting without trial noise.

A fall ends a try in the copy, where the engine's fighter gets up and fights
on, so each fight is compared to its first fall: in which fights one came,
when, and whose. `--engine FALLS.csv` (the file `print_ai_falls` writes with
`RP_FALLS`) sets the engine's first fall in the same fights beside the
copy's, fight by fight.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\engine_fights.py RUN\\policy.pt --folder COPY [--seeds 1-40] [--engine FALLS.csv]

The 2026-12-18 question it was built for: the AI falls 2 to 10 times as
often in the engine's test fights as in practice. Same keys and start in
both: if the copy falls as often, the test's conditions are what differ; if
not, the two bodies move differently.

`--feet` also reads how the copy's fighters stand on one foot and slide on it,
as the engine's `print_one_leg` does (2026-12-20, the user: "the AI stands on
one leg and somehow slides forward and pushes the opponent"): the share of the
steps on one foot, how fast that foot slides, and how hard the floor bears it
and pushes it along. A foot that slides forward with the body's weight on it
and no push back from the floor is a fault of the floor.

`--apart` reads how far apart the copy's fighters stand and what they were
doing as they came nearer or went farther, as the engine's
`print_how_far_apart` does (2026-12-25: on the skeleton solved whole the game's
fighters stood farther apart than on today's). Read-only.
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MASK = (1 << 64) - 1
# The engine's fights: how long (`FIGHT_SECONDS`), and how far apart the
# fighters stand as they start (`fighter::SIDE_FIGHTER_SPACING`).
FIGHT_SECONDS = 20.0
ENGINE_STEPS = 1200
SPACING = 0.78


class RandomMoves:
    """`side_fights::RandomMoves`: xorshift64, a key about four times a
    second for each fighter, the left's first."""

    def __init__(self, seed: int):
        self.state = ((seed * 0x9E3779B97F4A7C15) & MASK) | 1

    def next(self) -> int:
        x = self.state
        x ^= (x << 13) & MASK
        x ^= x >> 7
        x ^= (x << 17) & MASK
        self.state = x
        return x

    def next_step(self) -> list[str | None]:
        made = [None, None]
        for body in range(2):
            if self.next() % 15 != 0:
                continue
            pick = self.next() % 10
            made[body] = ("jab", "jab", "cross", "cross", "in", "out", "hold", "hold", "hold", "hold")[pick]
        return made


def engine_keys(seed: int) -> list[list[int]]:
    """Each engine step's key for each fighter, as the pair practice's key
    numbers (the holds, which the AI's fighters ignore, as none)."""
    import pair_env as pe

    keys = {"jab": pe.JAB_KEY, "cross": pe.CROSS_KEY, "in": pe.IN_KEY, "out": pe.OUT_KEY}
    moves = RandomMoves(seed)
    return [[keys.get(made, pe.NO_KEY) for made in moves.next_step()] for _ in range(ENGINE_STEPS)]


# As `print_one_leg` reads the engine's: a foot whose heel and ball are both
# this far off the floor is up (cm), and one moving along it this fast slides
# (m/s).
OFF_FLOOR_CM, SLIDING = 3.0, 0.1


class Feet:
    """Reads both fighters' feet in the copy after each of the engine's steps:
    a row a foot (lead 0, rear 1): the step, the fighter, how high its lower
    end is (cm), how fast that end goes forward (m/s, none off the floor), and
    the floor's push on the foot up and forward, in its body's weights."""

    def __init__(self, world):
        import mujoco

        self.mj, self.world, self.rows, self.steps = mujoco, world, [], 0
        m = world.model
        self.floor = m.geom("floor").id
        self.feet = []
        for s in world.sides:
            rig = s.f.meta["rig"]
            self.feet.append([[m.geom(f"{s.f.prefix}sole{foot}_{at}").id for at in (0, 1)] for foot in rig["feet"]])
        self.weight = [sum(m.body_mass[b] for b in s.bodies) * float(-m.opt.gravity[2]) for s in world.sides]
        self.facing = (1.0, -1.0)
        self.was = self.places()

    def places(self):
        d, m = self.world.data, self.world.model
        return [[[(float(d.geom_xpos[g][0]), float(d.geom_xpos[g][2] - m.geom_size[g][0])) for g in foot]
                 for foot in feet] for feet in self.feet]

    def read(self):
        d = self.world.data
        push = {}
        force = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]
            if self.floor not in (c.geom1, c.geom2):
                continue
            part = int(c.geom2 if c.geom1 == self.floor else c.geom1)
            self.mj.mj_contactForce(self.world.model, d, k, force)
            # The contact's frame's rows are its normal and its two ways
            # along the floor; the force is on the second geom.
            on = c.frame.reshape(3, 3).T @ force[:3] * (1.0 if c.geom2 == part else -1.0)
            x, z = push.get(part, (0.0, 0.0))
            push[part] = (x + on[0], z + on[2])
        now = self.places()
        for k in range(2):
            for side in range(2):
                ends = now[k][side]
                end = int(ends[1][1] < ends[0][1])
                low = min(ends[0][1], ends[1][1]) * 100.0
                speed = float("nan")
                if low < 1.0 and self.was[k][side][end][1] * 100.0 < 1.0:
                    speed = (ends[end][0] - self.was[k][side][end][0]) * self.facing[k] * 60.0
                across = sum(push.get(g, (0.0, 0.0))[0] for g in self.feet[k][side]) * self.facing[k]
                up = sum(push.get(g, (0.0, 0.0))[1] for g in self.feet[k][side])
                self.rows.append((self.steps, k, side, low, speed, up / self.weight[k], across / self.weight[k]))
        self.was = now
        self.steps += 1


def feet_summary(rows: np.ndarray) -> None:
    """Prints what `print_one_leg` prints of the engine's feet, from rows of
    the fight's seed and `Feet`'s."""
    lead, rear = rows[rows[:, 3] == 0], rows[rows[:, 3] == 1]
    up = np.stack([lead[:, 4], rear[:, 4]], 1) >= OFF_FLOOR_CM
    on_rear, on_lead = up[:, 0] & ~up[:, 1], up[:, 1] & ~up[:, 0]
    print(f"  on the rear foot alone {100 * on_rear.mean():.1f}% of the steps, on the lead foot alone "
          f"{100 * on_lead.mean():.1f}%, both feet up {100 * (up[:, 0] & up[:, 1]).mean():.1f}% "
          f"({len(up) / 3600:.1f} fighter-minutes)")
    alone = on_rear | on_lead
    for name, foot in (("on one foot", np.concatenate([rear[on_rear], lead[on_lead]])),
                       ("on two feet", np.concatenate([lead[~alone], rear[~alone]]))):
        foot = foot[foot[:, 4] < 1.0]
        speed = np.nan_to_num(foot[:, 5])
        for way, which in (("sliding forward", speed >= SLIDING), ("sliding back", speed <= -SLIDING),
                           ("still", np.abs(speed) < SLIDING)):
            if not which.any():
                print(f"  {name}, the foot {way}: never")
                continue
            print(f"  {name}, the foot {way}: {100 * which.mean():.0f}% of the steps, {np.median(speed[which]):.2f} m/s at "
                  f"the middle; the floor bore it with {np.median(foot[which, 6]):.2f} of the weight at the middle; "
                  f"pushed it {foot[which, 7].mean():+.2f} of the weight forward on average")


# As `print_how_far_apart` reads the engine's fights: what a fighter was doing,
# the first that holds, and how long a blow counts, in the engine's steps.
DOING = ("just hit", "its punch just landed", "punching", "stepping in", "stepping back", "standing")
JUST = 30


class Apart:
    """Reads after each of the engine's steps how far forward each fighter went
    (body heights) and what it was doing, and the hips' distance each second."""

    def __init__(self, world):
        self.world, self.steps = world, 0
        self.forward, self.time = np.zeros(len(DOING)), np.zeros(len(DOING))
        self.gaps = []
        self.hit, self.landed = [-JUST, -JUST], [-JUST, -JUST]
        self.known = [None, None]
        self.stood = [world.stands_at(k) for k in range(2)]

    def read(self):
        import fighter_env as fe
        import pair_env as pe

        for k, s in enumerate(self.world.sides):
            punch = s.punch
            if punch is not None and punch.landed_after is not None and self.known[k] is not punch:
                self.known[k] = punch
                self.landed[k] = self.hit[1 - k] = self.steps
        for k, s in enumerate(self.world.sides):
            at = self.world.stands_at(k)
            if self.steps - self.hit[k] < JUST:
                doing = 0
            elif self.steps - self.landed[k] < JUST:
                doing = 1
            elif s.move in (pe.JAB, pe.CROSS):
                doing = 2
            elif s.move == fe.ADVANCE:
                doing = 3
            elif s.move == fe.RETREAT:
                doing = 4
            else:
                doing = 5
            self.forward[doing] += at - self.stood[k]
            self.time[doing] += 1.0 / 60.0
            self.stood[k] = at
        if self.steps % 60 == 59:
            self.gaps.append(self.world.apart())
        self.steps += 1


def apart_summary(fights: list[dict]) -> None:
    """Prints what `print_how_far_apart` prints of the engine's fights; each
    fight counts to its end, a fall's or a knockout's, scaled to 20 s."""
    cm = 175.0
    fighters = 2 * sum(f["apart"].steps for f in fights) / ENGINE_STEPS
    gaps = []
    for second in range(0, 20, 2):
        still = [f["apart"].gaps[second] for f in fights if len(f["apart"].gaps) > second]
        gaps.append(f"{np.mean(still):.2f}" if still else "-")
    every = [gap for f in fights for gap in f["apart"].gaps]
    print(f"  hips apart every 2 s from 1 s on, in body heights: {' '.join(gaps)}; on average {np.mean(every):.3f}")
    thrown, landed = (sum(sum(f[what]) for f in fights) for what in ("punches", "landed"))
    print(f"  punches thrown {thrown}, landed {landed} ({100 * landed / max(thrown, 1):.0f}%)")
    for at, what in enumerate(DOING):
        took = sum(f["apart"].time[at] for f in fights) / fighters
        went = cm * sum(f["apart"].forward[at] for f in fights) / fighters
        print(f"  {what:<24} {took:5.2f} s  {went:+7.1f} cm  {went / max(took, 1e-9):+6.1f} cm/s")


def play(policy: Path, folder: Path, seeds: list[int], spacing: float, feet: bool = False,
         apart: bool = False) -> list[dict]:
    """Plays each fight in the copy to its first fall, a knockout, or its end."""
    import torch
    import pair_env as pe
    from pair_env import PairPractice
    from ppo import OBS, Actor, Normaliser, engine_action, load_actor, stance_action

    # One thread a worker: PyTorch takes every core for this small network
    # otherwise, and the workers wait on one another (5 fights in 5 minutes
    # beside the engine's own, 2026-12-20).
    torch.set_num_threads(1)
    saved = torch.load(policy, map_location="cpu", weights_only=False)
    actor, norm = Actor(stance_action(folder)), Normaliser(OBS)
    load_actor(actor, saved["actor"])
    norm.load_state_dict(saved["norm"])
    pe.START_SPACINGS = (spacing,)
    fights = []
    for seed in seeds:
        world = PairPractice(folder, seed, vary=False)
        obs = world.reset()
        for s in world.sides:
            s.player = pe.IDLE
        script = engine_keys(seed)
        step = [0]
        watch = Feet(world) if feet else None
        gaps = Apart(world) if apart else None

        def press(world=world, script=script, step=step, watch=watch, gaps=gaps):
            for reader in (watch, gaps):
                if reader is not None:
                    reader.read()
            if step[0] < len(script):
                for s, key in zip(world.sides, script[step[0]]):
                    if key != pe.NO_KEY:
                        s.keys.append(key)
            step[0] += 1

        world.on_engine_step = press
        fight = {"seed": seed, "fell": None, "at": None, "knockout": False, "landed": [0, 0], "punches": [0, 0]}
        while world.time < FIGHT_SECONDS - 1e-9:
            with torch.no_grad():
                acts = engine_action(torch.tanh(actor(norm(torch.as_tensor(obs, dtype=torch.float32))))).numpy()
            obs, _pay, fell, _out, info = world.step(acts)
            for k in range(2):
                fight["landed"][k] += int(info[k]["landed"] > 0)
                fight["punches"][k] += int(info[k]["punched"] > 0)
            if fell.any():
                fight["fell"] = [k for k in range(2) if fell[k]]
                fight["at"] = world.time
                break
            if world.knocked_out:
                fight["knockout"], fight["at"] = True, world.time
                break
        if watch is not None:
            fight["feet"] = np.array([(seed, *row) for row in watch.rows])
        if gaps is not None:
            gaps.world, gaps.known = None, None
            fight["apart"] = gaps
        fights.append(fight)
        who = "none" if fight["fell"] is None else "+".join("left right".split()[k] for k in fight["fell"])
        at = "" if fight["at"] is None else f" at {fight['at']:.2f} s"
        print(f"  fight {seed}: first fall {who}{at}{', knockout' if fight['knockout'] else ''}; "
              f"punches {fight['punches']}, landed {fight['landed']}", flush=True)
    return fights


def engine_first_falls(path: Path) -> dict[int, tuple[float, str]]:
    """The first fall of each fight in `print_ai_falls`'s `falls.csv`: its
    time in seconds and whose, by seed."""
    first: dict[int, tuple[float, str]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            seed, step = int(row["seed"]), int(row["step"])
            at = step / 60.0
            if seed not in first or at < first[seed][0]:
                first[seed] = (at, row.get("fighter", row.get("body", "?")))
    return first


def summary(name: str, firsts: dict[int, float | None], seeds: list[int], ended: dict[int, float] | None = None) -> None:
    """How many fights had a fall within the fight, when, and the fights'
    first falls a minute of play before them (a fight played to its first
    fall, or to `ended`'s time, a knockout's, or to its end)."""
    times = [firsts[s] for s in seeds if firsts.get(s) is not None]
    ended = ended or {}
    played = sum(firsts[s] if firsts.get(s) is not None else ended.get(s, FIGHT_SECONDS) for s in seeds)
    rate = len(times) / (played / 60.0) if played > 0 else 0.0
    median = float(np.median(times)) if times else float("nan")
    print(f"{name}: a fall in {len(times)} of {len(seeds)} fights, the first at {median:.1f} s at the middle; "
          f"{rate:.2f} first falls a minute of play before them")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy", type=Path)
    p.add_argument("--folder", type=Path, required=True, help="the copy the AI practised on")
    p.add_argument("--seeds", default="1-40", help="fights, as 1-40 or 3,8,12")
    p.add_argument("--spacing", type=float, default=SPACING, help="body heights apart at the start")
    p.add_argument("--engine", type=Path, help="print_ai_falls's falls.csv for the same AI and fights")
    p.add_argument("--feet", action="store_true", help="also read how they stand on one foot and slide on it")
    p.add_argument("--apart", action="store_true", help="also read how far apart they stand and what moves them")
    p.add_argument("--workers", type=int, default=1, help="fights played at once")
    args = p.parse_args()
    if "-" in args.seeds:
        a, b = args.seeds.split("-")
        seeds = list(range(int(a), int(b) + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",")]
    print(f"{args.policy} in the copy {args.folder}, the engine's fights {args.seeds}:")
    if args.workers > 1:
        shares = [share for share in (seeds[k::args.workers] for k in range(args.workers)) if share]
        with ProcessPoolExecutor(len(shares)) as pool:
            runs = [pool.submit(play, args.policy, args.folder, share, args.spacing, args.feet, args.apart) for share in shares]
            fights = sorted((f for run in runs for f in run.result()), key=lambda f: f["seed"])
    else:
        fights = play(args.policy, args.folder, seeds, args.spacing, args.feet, args.apart)
    copy_firsts = {f["seed"]: (f["at"] if f["fell"] is not None else None) for f in fights}
    knockouts = {f["seed"]: f["at"] for f in fights if f["knockout"]}
    summary("the copy", copy_firsts, seeds, knockouts)
    if knockouts:
        print(f"  a knockout ended {len(knockouts)} of the copy's fights before any fall")
    if args.feet:
        feet_summary(np.concatenate([f["feet"] for f in fights]))
    if args.apart:
        apart_summary(fights)
    if args.engine:
        engine = engine_first_falls(args.engine)
        summary("the engine", {s: engine[s][0] if s in engine else None for s in seeds}, seeds)
        both = sum(1 for s in seeds if copy_firsts.get(s) is not None and s in engine)
        print(f"  a fall in both in {both} fights; in the engine only in "
              f"{sum(1 for s in seeds if s in engine and copy_firsts.get(s) is None)}, "
              f"in the copy only in {sum(1 for s in seeds if s not in engine and copy_firsts.get(s) is not None)}")


if __name__ == "__main__":
    main()
