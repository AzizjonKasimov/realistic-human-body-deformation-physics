"""How fast the MuJoCo copy of the fighter practises on this PC: samples (the
AI's actions, a thirtieth of a second of play each) a second, on one core
and on many at once, with random aims held a few actions each so that the
copy moves, falls and is stood up again as practice would.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\bench.py [--seconds 10] [--workers 1,8,14] [--observe]

`--observe` also reads what the AI sees after each action (`fighter_env`),
as practice must. The engine's own practice runs 400 to 560 samples a second
(`notes/improving-the-engine.md`, the runs table).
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--workers", default="1,8,14")
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--folder", default="output/mujoco")
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
