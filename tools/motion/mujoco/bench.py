"""How fast the MuJoCo copy of the fighter practises on this PC, in samples
(the AI's actions, a thirtieth of a second of play each) a second.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\bench.py [--seconds 10] [--workers 1,8,14] [--observe]
    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\bench.py --practice [--workers 8,10] [--envs 30] [--group 10] [--plain] [--pipes] [--no-punches]
    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\bench.py --profile [--envs 60] [--steps 150] [--plain] [--no-punches] [--policy RUN\\policy.pt] [--group G]

The first form times the copy alone, on one core and on many at once, with
random aims held a few actions each so that it moves, falls and is stood up
again; `--observe` also reads what the AI sees after each action
(`fighter_env.Fighter`). The engine's own practice runs 400 to 560 samples
a second (`notes/improving-the-engine.md`, the runs table).

`--practice` times the whole practice as `ppo.py` steps it, with the
punches, two fighters a world (`--no-punches`: a fighter alone), but no AI:
the pool of copies stepped together (`pool.Pool`), `--plain` with plain
`Practice` (`PairPractice`) copies in it, `--pipes` the old pool
(`ppo.Copies`), each worker count with `--envs` copies a worker (`--group`:
that many copies, with the punches worlds, at a time through their physics
steps). The actions hold the stance with a little noise and throw a punch
key's arm, as `test_batch.py`'s do; it prints the samples a second and, for
the pool, how long the main process waited on its workers.

`--profile` shows where one worker's time goes: `--envs` copies (with the
punches, `--envs` / 2 worlds) stepped in this process for `--steps` actions
by the fast twin (`--plain`: the reference), first timed, then under
cProfile, with MuJoCo's own share (`mj_step`) and the functions that took
the most time. `--policy` drives them with an AI's actions (`ppo.py`'s
`policy.pt`), whose punches land as in training; otherwise
`test_batch.Actions`. On 2026-12-15 it found 90% of a pair sample's 1,600
us in Python reading and moving the copies a world at a time, which
`pair_batch.PairBatch` took out.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_env import PAYS  # noqa: E402
from pool import GROUP, PAIR_GROUP  # noqa: E402


def worker(seconds: float, observe: bool, folder: str, queue) -> None:
    import mujoco

    from fighter_env import ACT, STEPS_PER_ACTION, Fighter

    f = Fighter(Path(folder))
    rng = np.random.default_rng()
    f.reset_stance()
    before = None
    action = np.zeros(ACT, dtype=np.float32)
    samples = 0
    falls = 0
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        if samples % 5 == 0:
            action = np.clip(rng.normal(0.0, 0.3, ACT), -1, 1).astype(np.float32)
        f.set_aims(f.aims(action))
        mujoco.mj_step(f.model, f.data, nstep=STEPS_PER_ACTION)
        if observe:
            now = f.observation(before, 0, 0.0, action)
            before = f.reading()
            if now[0] < 0.30 or f.fallen():
                falls += 1
                f.reset_stance()
                before = None
        samples += 1
    queue.put((samples, time.perf_counter() - start, falls))


def copy_alone(args) -> None:
    for count in [int(c) for c in args.workers.split(",")]:
        queue = mp.Queue()
        procs = [mp.Process(target=worker, args=(args.seconds, args.observe, args.folder, queue)) for _ in range(count)]
        for p in procs:
            p.start()
        results = [queue.get() for _ in procs]
        for p in procs:
            p.join()
        total = sum(s / t for s, t, _ in results)
        falls = sum(f for _, _, f in results)
        print(f"{count:2d} worker{'s' if count > 1 else ' '}: {total:9,.0f} samples a second "
              f"({total / count:,.0f} each{', reading what the AI sees' if args.observe else ''}; {falls} falls)")


def copies_in_process(args, plain: bool):
    """`args.envs` copies stepped in this process as a worker of the pool
    steps them: the fast twin, or with `plain` the reference."""
    seeds = list(range(args.envs))
    if args.no_punches:
        from batch_env import INFO_NAMES, PracticeBatch, PracticeList

        if plain:
            return PracticeList(Path(args.folder), seeds, True, False, INFO_NAMES)
        return PracticeBatch(Path(args.folder), seeds, True, False, INFO_NAMES, GROUP if args.group is None else args.group)
    from pair_env import INFO_NAMES, PairList

    if plain:
        return PairList(Path(args.folder), seeds, True, True, INFO_NAMES, args.pay)
    from pair_batch import PairBatch

    return PairBatch(Path(args.folder), seeds, True, True, INFO_NAMES, args.pay, PAIR_GROUP if args.group is None else args.group)


def profile(args) -> None:
    import cProfile
    import pstats

    if args.policy:
        from test_pair_batch import PolicyActions

        act = PolicyActions(Path(args.policy), args.envs, 0)
    else:
        from test_batch import Actions

        act = Actions(Path(args.folder), args.envs, 0)
        act.noise[:] = 0.1
    # The actions played once, then replayed on fresh copies, timed and
    # profiled, so that the AI's own time is left out.
    copies = copies_in_process(args, args.plain)
    obs = copies.reset()
    actions = []
    for _ in range(args.steps + 10):
        actions.append(act(obs))
        obs = copies.step(actions[-1])[0]
    kind = ("the reference (" + ("Practice" if args.no_punches else "PairPractice") + ")") if args.plain else (
        "the fast twin (" + ("PracticeBatch" if args.no_punches else "PairBatch") + ")")
    for profiled in (False, True):
        copies = copies_in_process(args, args.plain)
        copies.reset()
        for a in actions[:10]:
            copies.step(a)
        profiler = cProfile.Profile() if profiled else None
        start = time.perf_counter()
        if profiler:
            profiler.enable()
        for a in actions[10:]:
            copies.step(a)
        if profiler:
            profiler.disable()
        elapsed = time.perf_counter() - start
        samples = args.steps * args.envs
        if not profiled:
            print(f"{kind}, {args.envs} copies in one process: {elapsed / samples * 1e6:,.0f} us a sample "
                  f"({samples / elapsed:,.0f} samples a second)", flush=True)
            continue
        stats = pstats.Stats(profiler)
        physics = sum(v[2] for k, v in stats.stats.items() if k[2] == "<built-in method mujoco._functions.mj_step>")
        total = stats.total_tt
        print(f"Under the profiler: {total / samples * 1e6:,.0f} us a sample, MuJoCo's physics (mj_step) "
              f"{physics / samples * 1e6:,.0f} ({physics / total:.0%}); the functions that took the most time:")
        stats.sort_stats("tottime").print_stats(args.top)


def practice(args) -> None:
    from pool import Pool
    from test_batch import Actions

    if args.no_punches:
        from batch_env import INFO_NAMES
    else:
        from pair_env import INFO_NAMES
    info = [name for name in INFO_NAMES if name != "shaping"]
    for count in [int(c) for c in args.workers.split(",")]:
        if args.pipes:
            from ppo import Copies

            pool = Copies(args.folder, count, args.envs, 0, True, not args.no_punches)
            kind = "the old pool (pipes, Practice)"
        else:
            pool = Pool(args.folder, count, args.envs, 0, True, not args.no_punches, info=info, fast=not args.plain,
                        group=args.group, check_steps=0, pay=args.pay)
            twin, alone = ("PracticeBatch", "Practice") if args.no_punches else ("PairBatch", "PairPractice")
            kind = "the pool, " + (f"{twin} (group {args.group if args.group is not None else 'default'})"
                                   if pool.fast else alone)
        act = Actions(Path(args.folder), pool.count, 0)
        act.noise[:] = 0.1
        obs = pool.reset()
        steps, waited = 0, 0.0
        start = time.perf_counter()
        while time.perf_counter() - start < args.seconds:
            actions = act(obs)
            began = time.perf_counter()
            obs = pool.step(actions)[0]
            waited += time.perf_counter() - began
            steps += 1
        elapsed = time.perf_counter() - start
        pool.close()
        rate = steps * pool.count / elapsed
        print(f"{count:2d} workers x {args.envs} copies, {kind}: {rate:9,.0f} samples a second; "
              f"a step {elapsed / steps * 1e3:.1f} ms, {waited / steps * 1e3:.1f} of it waiting on the copies", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--workers", default="1,8,14")
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--folder", default="output/mujoco")
    parser.add_argument("--practice", action="store_true")
    parser.add_argument("--envs", type=int, default=30)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--pipes", action="store_true")
    parser.add_argument("--no-punches", action="store_true")
    parser.add_argument("--group", type=int, default=None,
                        help=f"copies (with the punches, worlds) at a time through their physics steps (0: all; left out, "
                             f"{GROUP}, for the pairs {PAIR_GROUP})")
    parser.add_argument("--pay", choices=PAYS, default="damage")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--steps", type=int, default=150, help="--profile: actions each copy takes")
    parser.add_argument("--policy", help="--profile: the actions of this AI (a ppo.py policy.pt)")
    parser.add_argument("--top", type=int, default=20, help="--profile: functions to list")
    args = parser.parse_args()
    if args.profile:
        profile(args)
    elif args.practice:
        practice(args)
    else:
        copy_alone(args)


if __name__ == "__main__":
    main()
