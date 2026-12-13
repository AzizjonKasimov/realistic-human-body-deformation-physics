"""The practising copies for `ppo.py`, faster: the same interface as
`ppo.Copies` (`reset`, `step`, `stats`, `close`, `count`, `envs`), but

- the arrays go through one block of shared memory, each worker woken by a
  semaphore, instead of being pickled through pipes;
- each worker steps its copies together (`batch_env.PracticeBatch`, read
  with numpy over all of them at once), after a start-up check that they
  practise exactly as `fighter_env.Practice` (`test_batch.check`); if they
  ever differ, as when `Practice` changed and its twin did not, the pool
  says so and steps plain `Practice` copies instead, slower but the same;
- with `halves=2`, each worker's copies are split in two halves that step
  in turn (`send` and `recv`), so that the AI's next actions for one half
  can be worked out while the other half steps.

The copies are the same as `Copies`' (copy `k` of worker `w` seeded
`(seed * 100 + w) * 1000 + k`); with one half they also lie in the same
order.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import ACT, OBS  # noqa: E402

STEP, RESET, STATS, CLOSE = 1, 2, 3, 4
RING = 8  # commands a worker may have waiting


def _layout(count: int, workers: int, info: int):
    return [
        ("actions", (count, ACT), np.float32),
        ("obs", (count, OBS), np.float32),
        ("final", (count, OBS), np.float32),
        ("pay", (count,), np.float32),
        ("fell", (count,), np.bool_),
        ("out", (count,), np.bool_),
        ("infos", (count, info), np.float32),
        ("ring", (workers, RING, 2), np.int32),
    ]


def _views(buffer, layout) -> dict:
    out, at = {}, 0
    for name, shape, dtype in layout:
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        out[name] = np.ndarray(shape, dtype=dtype, buffer=buffer, offset=at)
        at += (size + 63) // 64 * 64
    return out


def _size(layout) -> int:
    return sum((int(np.prod(shape)) * np.dtype(dtype).itemsize + 63) // 64 * 64 for _, shape, dtype in layout)


def _rows(w: int, h: int, count: int, workers: int, halves: int) -> slice:
    """Worker `w`'s copies of half `h`: each half is a block of the arrays,
    each worker's share of it a block within."""
    per = count // workers // halves
    start = h * (count // halves) + w * per
    return slice(start, start + per)


def _worker(name, layout, w, folder, envs, seed, vary, punches, info, fast, group, halves, count, workers, go, done,
            pipe):
    from batch_env import PracticeBatch, PracticeList

    shm = shared_memory.SharedMemory(name=name)
    try:
        arrays = _views(shm.buf, layout)
        per = envs // halves
        seeds = [seed * 1000 + k for k in range(envs)]
        if fast:
            groups = [PracticeBatch(Path(folder), seeds[h * per : (h + 1) * per], vary, punches, info, group)
                      for h in range(halves)]
        else:
            groups = [PracticeList(Path(folder), seeds[h * per : (h + 1) * per], vary, punches, info) for h in range(halves)]
        rows = [_rows(w, h, count, workers, halves) for h in range(halves)]
        returns = [np.zeros(per) for _ in range(halves)]
        lengths = [np.zeros(per, dtype=int) for _ in range(halves)]
        stats = {"length": [], "return": [], "fell": []}
        ring = arrays["ring"][w]
        seq = 0
        pipe.send("ready")
        while True:
            go.acquire()
            code, h = (int(v) for v in ring[seq % RING])
            seq += 1
            if code == STEP:
                at = rows[h]
                obs, pay, fell, out, final, infos = groups[h].step(arrays["actions"][at])
                arrays["obs"][at], arrays["pay"][at], arrays["fell"][at] = obs, pay, fell
                arrays["out"][at], arrays["final"][at], arrays["infos"][at] = out, final, infos
                returns[h] += pay
                lengths[h] += 1
                for k in np.flatnonzero(fell | out):
                    stats["length"].append(int(lengths[h][k]))
                    stats["return"].append(float(returns[h][k]))
                    stats["fell"].append(bool(fell[k]))
                    returns[h][k] = 0.0
                    lengths[h][k] = 0
                done[h].release()
            elif code == RESET:
                arrays["obs"][rows[h]] = groups[h].reset()
                done[h].release()
            elif code == STATS:
                pipe.send(stats)
                stats = {"length": [], "return": [], "fell": []}
            elif code == CLOSE:
                return
    except BaseException as e:  # noqa: BLE001 - told to the main process, then raised
        import traceback

        pipe.send(("error", f"worker {w}: {e!r}\n{traceback.format_exc()}"))
        raise
    finally:
        arrays = ring = None
        try:
            shm.close()
        except BufferError:  # a view still held as the process ends
            pass


class Pool:
    """`workers` processes of `envs` copies each (`ppo.Copies`' arguments),
    `info` the names of the info columns (`ppo.INFO`); `fast` steps them
    with `PracticeBatch` once `check_steps` steps of it matched `Practice`
    (0: trust it unchecked); `group` copies at a time through their physics
    steps in each worker (`PracticeBatch`; 0: all); `halves` 1 or 2."""

    def __init__(self, folder: str, workers: int, envs: int, seed: int, vary: bool, punches: bool, info=None,
                 fast: bool = True, group: int = 0, halves: int = 1, check_steps: int = 200):
        from batch_env import INFO_NAMES

        info = list(info) if info is not None else list(INFO_NAMES)
        if envs % halves:
            raise ValueError(f"{envs} copies a worker do not split into {halves} halves")
        self.envs, self.workers, self.halves = envs, workers, halves
        self.count = count = workers * envs
        self.per_half = count // halves
        self.check_message = "not checked"
        if fast and check_steps > 0:
            from test_batch import check

            try:
                seeds = [(seed * 100) * 1000 + k for k in range(min(envs, 6))]
                ok, said, _ = check(Path(folder), seeds, vary, punches, check_steps, info)
            except Exception as e:  # noqa: BLE001 - any failure means: do not trust it
                ok, said = False, f"it failed: {e!r}"
            self.check_message = said
            if not ok:
                print(f"WARNING: the fast copies (batch_env.PracticeBatch) no longer practise as fighter_env.Practice "
                      f"({said}); stepping Practice copies instead, slower. Bring PracticeBatch in step with "
                      f"Practice (test_batch.py).", flush=True)
                fast = False
        self.fast = fast
        layout = _layout(count, workers, len(info))
        self.shm = shared_memory.SharedMemory(create=True, size=_size(layout))
        self.arrays = _views(self.shm.buf, layout)
        self.arrays["ring"][:] = 0
        ctx = mp.get_context("spawn")
        self.go = [ctx.Semaphore(0) for _ in range(workers)]
        self.done = [[ctx.Semaphore(0) for _ in range(halves)] for _ in range(workers)]
        self.pipes, self.procs, self.seq = [], [], [0] * workers
        for w in range(workers):
            here, there = ctx.Pipe()
            proc = ctx.Process(target=_worker, daemon=True, args=(
                self.shm.name, layout, w, folder, envs, seed * 100 + w, vary, punches, info, fast, group, halves, count,
                workers, self.go[w], self.done[w], there))
            proc.start()
            self.pipes.append(here)
            self.procs.append(proc)
        for w in range(workers):
            self._expect(w, "ready")

    # -- talking to the workers -----------------------------------------
    def _expect(self, w: int, what):
        got = self.pipes[w].recv()
        if isinstance(got, tuple) and got and got[0] == "error":
            raise RuntimeError(got[1])
        if what is not None and got != what:
            raise RuntimeError(f"worker {w} said {got!r}")
        return got

    def _command(self, w: int, code: int, h: int = 0) -> None:
        self.arrays["ring"][w, self.seq[w] % RING] = (code, h)
        self.seq[w] += 1
        self.go[w].release()

    def _wait(self, w: int, h: int) -> None:
        while not self.done[w][h].acquire(timeout=5.0):
            if self.pipes[w].poll():
                self._expect(w, None)
            if not self.procs[w].is_alive():
                raise RuntimeError(f"worker {w} stopped")

    def _half(self, h: int) -> slice:
        return slice(h * self.per_half, (h + 1) * self.per_half)

    # -- the interface ----------------------------------------------------
    def reset(self) -> np.ndarray:
        for h in range(self.halves):
            for w in range(self.workers):
                self._command(w, RESET, h)
        for h in range(self.halves):
            for w in range(self.workers):
                self._wait(w, h)
        return self.arrays["obs"].copy()

    def send(self, h: int, actions: np.ndarray) -> None:
        """Half `h`'s copies start an action each (`actions`: its rows)."""
        self.arrays["actions"][self._half(h)] = actions
        for w in range(self.workers):
            self._command(w, STEP, h)

    def recv(self, h: int):
        """Waits for half `h`'s copies; gives what `step` gives, for its rows."""
        for w in range(self.workers):
            self._wait(w, h)
        at = self._half(h)
        a = self.arrays
        return [a["obs"][at].copy(), a["pay"][at].copy(), a["fell"][at].copy(), a["out"][at].copy(),
                a["final"][at].copy(), a["infos"][at].copy()]

    def step(self, actions: np.ndarray):
        """Every copy one action (`Copies.step`)."""
        for h in range(self.halves):
            self.send(h, actions[self._half(h)])
        parts = [self.recv(h) for h in range(self.halves)]
        return parts[0] if self.halves == 1 else [np.concatenate([p[i] for p in parts]) for i in range(6)]

    def stats(self) -> dict:
        for w in range(self.workers):
            self._command(w, STATS)
        merged = {"length": [], "return": [], "fell": []}
        for w in range(self.workers):
            s = self._expect(w, None)
            for key in merged:
                merged[key] += s[key]
        return merged

    def close(self) -> None:
        for w, proc in enumerate(self.procs):
            if proc.is_alive():
                self._command(w, CLOSE)
        for proc in self.procs:
            proc.join(timeout=5)
        self.arrays = None
        self.shm.close()
        self.shm.unlink()


def time_pool(pool: Pool, seconds: float, rng=None) -> float:
    """Steps `pool` with random actions for `seconds`; samples a second."""
    rng = rng or np.random.default_rng(0)
    pool.reset()
    actions = np.zeros((pool.count, ACT), dtype=np.float32)
    steps, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        actions[:, :16] = np.clip(rng.normal(0.0, 0.3, (pool.count, 16)), -1, 1)
        pool.step(actions)
        steps += 1
    return steps * pool.count / (time.perf_counter() - start)
