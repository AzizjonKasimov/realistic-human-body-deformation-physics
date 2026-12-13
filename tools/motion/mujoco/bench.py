"""How fast the MuJoCo copy of the fighter practises on this PC, in samples
(the AI's actions, a thirtieth of a second of play each) a second.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\bench.py [--seconds 10] [--workers 1,8,14] [--observe]
    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\bench.py --practice [--workers 10,16] [--envs 24] [--plain] [--pipes]

The first form times the copy alone, on one core and on many at once, with
random aims held a few actions each so that it moves, falls and is stood up
again; `--observe` also reads what the AI sees after each action
(`fighter_env.Fighter`). The engine's own practice runs 400 to 560 samples
a second (`notes/improving-the-engine.md`, the runs table).

`--practice` times the whole practice as `ppo.py` steps it, with the
partner and the punches (`--no-punches`: without), but no AI: the pool of
copies stepped together (`pool.Pool`), `--plain` with plain `Practice`
copies in it, `--pipes` the old pool (`ppo.Copies`), each worker count with
`--envs` copies a worker (`--group`: that many at a time through their
physics steps; `--halves 2`: in two halves stepped in turn). The actions hold the stance with a little noise
and throw a punch key's arm, as `test_batch.py`'s do; it prints the samples
a second and, for the pool, how long the main process waited on its
workers.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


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


def practice(args) -> None:
    from batch_env import INFO_NAMES
    from pool import Pool
    from test_batch import Actions

    info = [name for name in INFO_NAMES if name != "shaping"]
    for count in [int(c) for c in args.workers.split(",")]:
        if args.pipes:
            from ppo import Copies

            pool = Copies(args.folder, count, args.envs, 0, True, not args.no_punches)
            kind = "the old pool (pipes, Practice)"
        else:
            pool = Pool(args.folder, count, args.envs, 0, True, not args.no_punches, info=info, fast=not args.plain,
                        group=args.group, halves=args.halves, check_steps=0)
            kind = "the pool, " + (f"PracticeBatch ({args.group or args.envs // args.halves} at a time"
                                   f"{', two halves' if args.halves == 2 else ''})" if pool.fast else "Practice")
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
    parser.add_argument("--envs", type=int, default=24)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--pipes", action="store_true")
    parser.add_argument("--no-punches", action="store_true")
    parser.add_argument("--group", type=int, default=0, help="copies at a time through their physics steps (0: all)")
    parser.add_argument("--halves", type=int, default=1)
    args = parser.parse_args()
    if args.practice:
        practice(args)
    else:
        copy_alone(args)


if __name__ == "__main__":
    main()
